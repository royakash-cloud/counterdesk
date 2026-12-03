from counterdesk.retrieval import rank_chunks
from counterdesk.vectorstore import build_collection, search

print("indexed:", build_collection())

questions = [
    "Customer wants alprazolam but the senior pharmacist is not in the shop",
    "The fridge stopped working because of a power cut",
    "Customer is asking for an extra discount",
    "petrol price today",
]
for q in questions:
    print(f"\n{q}")
    for (my_id, my_score), hit in zip(rank_chunks(q), search(q)):
        print(f"  numpy {my_score:.3f} {my_id:10} | chroma {hit['score']:.3f} {hit['id']}")