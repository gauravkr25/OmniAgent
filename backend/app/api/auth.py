from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import bearer_scheme, get_current_user, get_db
from app.core.rate_limit import client_ip
from app.core.security import create_token, decode_token, hash_password, verify_password
from app.models import RevokedToken, User
from app.schemas import AuthResponse, LoginRequest, RegisterRequest, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    request.app.state.auth_limiter.check(f"reg:{client_ip(request)}")
    email = payload.email.lower().strip()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email is already registered")
    user = User(name=payload.name.strip(), email=email, password_hash=hash_password(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    s = request.app.state.settings
    token, _ = create_token(user.id, s.jwt_secret, s.jwt_algorithm, s.jwt_expire_minutes)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/login", response_model=AuthResponse)
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    request.app.state.auth_limiter.check(f"login:{client_ip(request)}")
    email = payload.email.lower().strip()
    user = db.scalar(select(User).where(User.email == email))
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    s = request.app.state.settings
    token, _ = create_token(user.id, s.jwt_secret, s.jwt_algorithm, s.jwt_expire_minutes)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/logout")
def logout(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    if creds:
        s = request.app.state.settings
        try:
            payload = decode_token(creds.credentials, s.jwt_secret, s.jwt_algorithm)
            jti = payload.get("jti")
            if jti and not db.get(RevokedToken, jti):
                db.add(RevokedToken(jti=jti))
                db.commit()
        except Exception:
            pass
    return {"status": "logged_out"}


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    return UserOut.model_validate(current_user)
