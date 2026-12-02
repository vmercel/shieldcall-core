# DEVLOG

Short dated notes on what changed and how it was tested. Failed attempts get one line too.

- 2026-12-01: Fixed red CI on main. (1) The workflow installed only requirements.txt, so tests importing shieldcall.serve (fastapi) could not run; it now installs requirements-serve.txt. (2) test_sip_listener_answers_over_loopback blocked the asyncio loop with a plain socket recvfrom while the listener shared that loop, so it always timed out; it now reads in an executor. Test result: tests/test_siprec_sip.py 21 passed, full suite 816 passed locally.
