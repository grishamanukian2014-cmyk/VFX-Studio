# Desktop appearance and website account

The desktop studio and director page default to the light theme. The header
switch saves the appearance in localStorage; it stores no account credentials.

Open **Параметры → Аккаунт VFX Studio AI** or the header **Аккаунт** link.
Sign in with an existing website account. Registration is available through the
website link. The bridge reads the real website session, plan and license statuses;
it does not grant a license or bypass commercial activation.

Account server origin, in priority order:

1. `VFX_ACCOUNT_ORIGIN` environment variable.
2. `server_url` in the distributed `config/desktop-license.json`.
3. `http://127.0.0.1:8085` for local development.

Production origins require HTTPS. Plain HTTP is accepted only for loopback.
Redirects are refused so credentials cannot be forwarded to a different origin.
The target server cannot be set by a browser request. Cloud session cookies and
CSRF tokens remain in Python memory; passwords are used only for the login request
and are not persisted. Closing the app requires signing in again. Logout attempts
server revocation and always clears the local session, even if offline; an offline
logout cannot revoke the remote session. Account responses have Cache-Control:
no-store. The account bridge is not mounted in token-authenticated remote engine
mode. Local generation does not require an account.

Login/account/logout integration has been tested against an HTTP fixture with real
cookie and CSRF handling. Production-domain HTTPS and paid license activation are
separate release checks. No cloud projects or local files are automatically synced.
