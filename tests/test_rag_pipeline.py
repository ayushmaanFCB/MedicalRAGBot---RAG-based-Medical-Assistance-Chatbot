import sys
import os

# Point to project root, not the tests folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from components.rag_pipeline import rag_pipeline

# -----------------------------------
# TEST QUERY
# -----------------------------------

query = "I have running nose and warm body temperature."

# -----------------------------------
# RUN PIPELINE
# -----------------------------------

print("\n" + "=" * 70)
print("MEDICAL CHATBOT — PIPELINE TEST")
print("=" * 70)
print(f"\nUser Query:\n{query}\n")

response = rag_pipeline(query)

print("=" * 70)
print("FINAL RESPONSE")
print("=" * 70)
print(f"\n{response}\n")
print("=" * 70)
