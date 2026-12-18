from pathlib import Path
import tarfile
import random
import csv

DOSSIER = Path(__file__).parent
ARCHIVE = DOSSIER / "aclImdb_v1.tar.gz"
OUTPUT = DOSSIER / "reviews_5000.csv"

if not ARCHIVE.exists():
    raise FileNotFoundError(
        "Archive aclImdb_v1.tar.gz introuvable dans le dossier projet4. "
        "Garde l'archive téléchargée précédemment dans ce dossier."
    )

print("Lecture du dataset IMDb de Stanford...")

positive_reviews = []
negative_reviews = []

with tarfile.open(ARCHIVE, "r:gz") as archive:
    for member in archive.getmembers():
        name = member.name.replace("\\", "/")

        if not member.isfile() or not name.endswith(".txt"):
            continue

        # On utilise uniquement les commentaires du dossier train
        if name.startswith("aclImdb/train/pos/"):
            file = archive.extractfile(member)
            if file is not None:
                review = file.read().decode("utf-8", errors="replace").strip()
                if review:
                    positive_reviews.append(review)

        elif name.startswith("aclImdb/train/neg/"):
            file = archive.extractfile(member)
            if file is not None:
                review = file.read().decode("utf-8", errors="replace").strip()
                if review:
                    negative_reviews.append(review)

if len(positive_reviews) < 2500 or len(negative_reviews) < 2500:
    raise ValueError("Pas assez de commentaires pour créer un dataset de 5000 lignes.")

# Sélection reproductible de 2500 commentaires de chaque classe
random.seed(42)
positive_sample = random.sample(positive_reviews, 2500)
negative_sample = random.sample(negative_reviews, 2500)

rows = []

for review in positive_sample:
    rows.append([review, "positive"])

for review in negative_sample:
    rows.append([review, "negative"])

random.shuffle(rows)

with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["text", "label"])
    writer.writerows(rows)

print("\nDataset créé avec succès !")
print("Fichier :", OUTPUT)
print("Nombre total :", len(rows))
print("Positive :", sum(1 for row in rows if row[1] == "positive"))
print("Negative :", sum(1 for row in rows if row[1] == "negative"))
print("Colonnes : text, label")
