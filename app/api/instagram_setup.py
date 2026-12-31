"""Private browser entry points for the owner's publishing connections."""
from base64 import b64encode
from hashlib import sha256

from fastapi.responses import HTMLResponse

from app.api.publishing import PREFIX, PRIVATE


STYLE = """
:root { color-scheme: dark; font-family: system-ui, sans-serif; color: #f1f5f5; background: #101819; }
body { margin: 0; }
main { box-sizing: border-box; width: min(100%, 37rem); margin: 10vh auto 0; padding: 2rem; }
a { color: #90cfc1; }
h1 { margin: 2rem 0 .75rem; font-size: clamp(1.9rem, 6vw, 2.5rem); letter-spacing: -.04em; }
p { max-width: 44ch; line-height: 1.6; color: #bccbcd; }
button { font: inherit; font-weight: 650; padding: .7rem 1rem; border: 0; border-radius: .45rem;
         color: #10211d; background: #90cfc1; cursor: pointer; margin-top: .5rem; }
button:disabled { opacity: .55; cursor: default; }
:focus-visible { outline: 2px solid #f1f5f5; outline-offset: 4px; }
"""
SCRIPT = """
const button = document.querySelector('button');
const status = document.querySelector('[role=status]');
const link = document.querySelector('#sign-in');
button.disabled = false;
button.addEventListener('click', async () => {
    button.disabled = true;
    link.hidden = true;
    status.textContent = 'Opening __PROVIDER__…';
    try {
        const options = {method: 'POST', redirect: 'error', signal: AbortSignal.timeout(12000)};
        const session = await fetch('__PREFIX__/session', options);
        if (session.status !== 204) throw new Error('Owner session unavailable');
        const authorization = await fetch('__PREFIX__/__PLATFORM__/authorization', options);
        if (!authorization.ok) throw new Error('__PROVIDER__ sign-in unavailable');
        const destination = new URL((await authorization.json()).url);
        if (destination.origin !== '__ORIGIN__' || destination.pathname !== '__PATH__') {
            throw new Error('Unexpected __PROVIDER__ sign-in URL');
        }
        link.href = destination.href;
        link.hidden = false;
        status.textContent = 'If __PROVIDER__ does not open, use the sign-in link below.';
        window.location.assign(destination.href);
    } catch {
        status.textContent = 'Could not open __PROVIDER__ sign-in. Try again.';
    } finally {
        button.disabled = false;
    }
});
window.addEventListener('pageshow', () => {
    button.disabled = false;
    status.textContent = '';
    link.hidden = true;
});
"""
PAGES = {
    "instagram": dict(provider="Meta", name="Instagram", origin="https://www.facebook.com", path="/dialog/oauth",
        text="""Continue to Meta to share your Freeclip professional account and grant profile access
       and Reel publishing permission."""),
    "youtube": dict(provider="Google", name="YouTube", origin="https://accounts.google.com", path="/o/oauth2/v2/auth",
        text="""Continue to Google and choose the account and channel that should receive your Shorts.
       Google may warn that it has not verified this app. This is your own app, so choose Advanced to continue."""),
}


def _digest(content):
    return "'sha256-" + b64encode(sha256(content.encode()).digest()).decode("ascii") + "'"


def setup_page(platform="instagram"):
    page = PAGES[platform]
    script = SCRIPT
    for name, value in (("__PREFIX__", PREFIX), ("__PLATFORM__", platform), ("__PROVIDER__", page["provider"]),
                        ("__ORIGIN__", page["origin"]), ("__PATH__", page["path"])):
        script = script.replace(name, value)
    return HTMLResponse(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connect {page["name"]} · Freeclip</title>
<style>{STYLE}</style>
<main>
    <a href="/">Freeclip workspace</a>
    <h1>Connect {page["name"]}</h1>
    <p>{page["text"]}</p>
    <button type="button" disabled>Continue to {page["provider"]}</button>
    <p role="status"></p>
    <a id="sign-in" hidden>Open {page["provider"]} sign-in</a>
    <noscript>Enable JavaScript to start the secure owner session.</noscript>
</main>
<script>{script}</script>
</html>""", headers={**PRIVATE, "Referrer-Policy": "same-origin", "Content-Security-Policy": (
        f"default-src 'none'; script-src {_digest(script)}; style-src {_digest(STYLE)}; "
        "connect-src 'self'; form-action 'none'; "
        "base-uri 'none'; frame-ancestors 'none'")})
