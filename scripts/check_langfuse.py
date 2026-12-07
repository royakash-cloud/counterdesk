"""Milestone 6, step 1: check the Langfuse keys in .env and send one test trace.

Prints only whether each variable is set, never its value.
"""
import os

from dotenv import load_dotenv

load_dotenv()  # the SDK reads environment variables, so load .env first

REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")


def main():
    missing = [name for name in REQUIRED if not os.getenv(name)]
    for name in REQUIRED:
        print(f"{name:<22} {'set' if os.getenv(name) else 'MISSING'}")
    if missing:
        print("\nAdd the missing variables to .env (values from your Langfuse project settings), then rerun.")
        return

    from langfuse import get_client

    langfuse = get_client()
    try:
        ok = langfuse.auth_check()
    except Exception as e:
        print(f"\nauth_check failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        return
    print(f"\nauth_check: {'OK' if ok else 'FAILED'}")
    if not ok:
        return

    with langfuse.start_as_current_observation(as_type="span", name="counterdesk-setup-check") as span:
        span.update(input={"check": "hello"}, output={"status": "Langfuse is connected"})
    langfuse.flush()  # short script: send the trace before exiting
    print("Test trace 'counterdesk-setup-check' sent. Open your Langfuse project > Tracing to see it.")


if __name__ == "__main__":
    main()