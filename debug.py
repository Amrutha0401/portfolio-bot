"""Quick sanity check that app.agents.workflow imports cleanly and exposes `graph`."""

import os
import sys

# Force python to look in the current directory
sys.path.append(os.getcwd())

print("Attempting to import workflow...")
try:
    from app.agents import workflow

    print("Workflow module loaded successfully.")

    if hasattr(workflow, "graph"):
        print("✅ SUCCESS: 'graph' found in workflow.")
    else:
        print("❌ FAIL: Module loaded, but 'graph' variable is missing.")
        print("Variables found:", dir(workflow))

except ImportError as e:
    print(f"❌ IMPORT ERROR: {e}")
except Exception as e:
    print(f"❌ SYNTAX/RUNTIME ERROR inside workflow.py: {e}")
