"""Private browser entry point for the Instagram owner connection."""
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
form { margin-top: 1.75rem; }
button { font: inherit; font-weight: 650; padding: .7rem 1rem; border: 0; border-radius: .45rem;
         color: #10211d; background: #90cfc1; cursor: pointer; }
button:disabled { opacity: .55; cursor: default; }
:focus-visible { outline: 2px solid #f1f5f5; outline-offset: 4px; }
"""
SCRIPT = f"""
const form = document.querySelector('form');
const button = form.querySelector('button');
const status = document.querySelector('[role=status]');
button.disabled = false;
form.addEventListener('submit', async event => {{
    event.preventDefault();
    button.disabled = true;
    status.textContent = 'Opening Meta…';
    try {{
        const session = await fetch('{PREFIX}/session', {{method: 'POST', redirect: 'error'}});
        if (session.status !== 204) throw new Error('Owner session unavailable');
        form.submit();
    }} catch {{
        status.textContent = 'Could not start your owner session. Sign in to Freeclip and try again.';
        button.disabled = false;
    }}
}});
window.addEventListener('pageshow', () => {{ button.disabled = false; status.textContent = ''; }});
"""


def _digest(content):
    return "'sha256-" + b64encode(sha256(content.encode()).digest()).decode("ascii") + "'"


def setup_page():
    return HTMLResponse(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connect Instagram · Freeclip</title>
<style>{STYLE}</style>
<main>
    <a href="/">Freeclip workspace</a>
    <h1>Connect Instagram</h1>
    <p>Continue to Meta to share your Freeclip professional account and grant profile access
       and Reel publishing permission. Sending is disabled during this check.</p>
    <form action="{PREFIX}/instagram/connect" method="post">
        <button disabled>Continue to Meta</button>
    </form>
    <p role="status"></p>
    <noscript>Enable JavaScript to start the secure owner session.</noscript>
</main>
<script>{SCRIPT}</script>
</html>""", headers={**PRIVATE, "Referrer-Policy": "same-origin", "Content-Security-Policy": (
        f"default-src 'none'; script-src {_digest(SCRIPT)}; style-src {_digest(STYLE)}; "
        "connect-src 'self'; form-action 'self' https://www.facebook.com; "
        "base-uri 'none'; frame-ancestors 'none'")})
