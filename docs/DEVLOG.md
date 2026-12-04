# DEVLOG

Short dated notes on what changed and how it was tested. Failed attempts get one line too.

- 2026-12-01: Fixed red CI on main. (1) The workflow installed only requirements.txt, so tests importing shieldcall.serve (fastapi) could not run; it now installs requirements-serve.txt. (2) test_sip_listener_answers_over_loopback blocked the asyncio loop with a plain socket recvfrom while the listener shared that loop, so it always timed out; it now reads in an executor. Test result: tests/test_siprec_sip.py 21 passed, full suite 816 passed locally.
- 2026-12-02: Added shieldcall-site .github/workflows/keepalive.yml (weekly REST ping so the free Supabase project does not pause; retries 3x, fails loudly if the API is down). Test: YAML parsed, endpoint and key extraction logic checked against the live page; live Supabase host not resolving today (project likely paused), so the first scheduled run will report that until the project is restored. No core code changed.
- 2026-12-03: Site: added Apache-2.0 LICENSE, #collaborate and #faq sections (before the interest form, nav links added). Tests: inline JS parses, CI content checks (Apache-2.0, repo links, interest_signups, Research prototype) pass locally, site returns 200. FAQ restates beta-only, no users, no pilots. Supabase host still not resolving (paused).
