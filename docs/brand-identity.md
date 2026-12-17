# Brand identity

Company and website brand: **Viesta**.
Desktop product and native window title: **VFX Studio**.
Company attribution: **by Viesta**, displayed separately next to the app logo.
The attribution must not be appended to the native window title.

The supplied Viesta artwork is bundled unchanged as `viesta-logo.png` in both
website and desktop assets. Source SHA256:
`8f7889eecc90a3e3e87aee6e5320afcdef9b73cb6242e463a20d6b4d079493f8`.
CSS clips outer whitespace on the website; no generated/repainted logo is used.

Website defaults use Viesta. Explicitly saved administrator branding takes
precedence and is preserved. Existing app data paths, API identifiers, signing
contracts and Windows application identity are retained for compatibility.
The current source preview is updated; historical packaged release ZIPs are not
modified. The next desktop build uses Viesta as CompanyName and VFX Studio as
ProductName while retaining executable filenames for compatibility.
