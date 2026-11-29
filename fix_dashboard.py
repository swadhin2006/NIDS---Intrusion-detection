"""Fix all update_layout(**PL, calls to use pl() helper instead."""
import re

with open("dashboard.py", "r", encoding="utf-8") as f:
    src = f.read()

# Strategy: replace every occurrence of
#   .update_layout(**PL, ...stuff... )
# with
#   .update_layout(**pl(...stuff...))
#
# Since PL no longer has margin, this removes the conflict entirely.
# We do a simple text replacement: **PL, -> **pl(
# Then find the matching closing paren and change ) -> ))

# Simple pass: just replace "**PL," -> "**pl(" 
# and then fix each such call's closing paren.

# Actually the cleanest: since pl() merges PL + extras,
# we just change **PL, to nothing and add pl() call.
# But multi-line is hard. 
# 
# EASIEST correct fix: just don't use **PL at all.
# Replace  .update_layout(**PL,  with  .update_layout(
# and inject the PL keys explicitly in each call.
# 
# Even easier: define PL without margin, keep using **PL,
# that way there's NO conflict — the only issue was margin being in BOTH PL and the call.
# Since we already removed margin from PL, just revert the pl() helper
# and go back to using **PL, everywhere directly.

# Remove the pl() helper (not needed anymore since PL has no margin)
src = re.sub(
    r"\ndef pl\(\*\*extra\):.*?return out\n",
    "\n",
    src,
    flags=re.DOTALL
)

# Fix the TWO remaining explicit margin= conflicts 
# (fig_cat and fig_feat which pass margin= alongside **PL,)
# They already work because PL has no margin now — no conflict.

with open("dashboard.py", "w", encoding="utf-8") as f:
    f.write(src)

print("Fixed.")
