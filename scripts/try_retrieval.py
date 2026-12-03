from counterdesk.retrieval import build_index, rank_chunks

chunks, vectors = build_index()
print("vectors:", vectors.shape)

questions = [
    "Customer wants alprazolam but the senior pharmacist is not in the shop",
    "The fridge stopped working because of a power cut",
    "Customer is asking for an extra discount",
    "petrol price today",
]
for q in questions:
    print(f"\n{q}")
    for chunk_id, score in rank_chunks(q):
        print(f"  {score:.3f}  {chunk_id}")