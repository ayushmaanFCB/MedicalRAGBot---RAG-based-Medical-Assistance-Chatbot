from components.rag_pipeline import (
    rag_pipeline,
)

if __name__ == "__main__":

    question = "I have mild fever"

    response = rag_pipeline(question=question)

    print("\nGenerated Response:\n")
    print(response)
