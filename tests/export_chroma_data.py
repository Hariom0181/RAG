
import json
import chromadb
from pathlib import Path

# Connect to the existing persistent database
client = chromadb.PersistentClient(
    path="data/chroma_db"
)

# Access the existing collection
collection = client.get_collection(
    name="rag_documents"
)

# Retrieve all stored records
records = collection.get(
    include=["documents", "metadatas"]
)

# Prepare the export
export_data = []

for i in range(len(records["ids"])):
    export_data.append({
        "id": records["ids"][i],
        "document": records["documents"][i],
        "metadata": records["metadatas"][i]
    })

# Save records as JSON
output_path = Path("chroma_export.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        export_data,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Database export completed!")
print("Total records:", len(export_data))
print("Saved to:", output_path.resolve())
