import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from components.langchain_agent import run_agent

query = "I have chest pain and difficulty breathing since this morning."
print(f"Query: {query}\n")

result = run_agent(query)

print("\n" + "=" * 60)
print("FINAL RESPONSE:")
print("=" * 60)
print(result["response"])
print("\nCONDITION:", result["condition"])
print("\nREASONING STEPS:")
for i, step in enumerate(result["reasoning"], 1):
    print(f"\nStep {i} — {step['tool']}")
    print(f"Input: {step['input'][:100]}...")
    print(f"Output: {step['output'][:150]}...")
