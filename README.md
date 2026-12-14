# Trouve ton PFE : agent IA d'orientation (RAG + LLM)

Un agent qui compare ton CV au PFE book de ton école, classe les sujets qui te correspondent, explique tes points forts et tes lacunes pour chacun, et prépare ton entretien.

Projet académique réalisé dans le cadre d'un module sur les agents IA.

![Sujets recommandés pour le profil](docs/captures/sujets.png)

## Ce que fait l'agent

- **Lit ton CV et le PFE book** (PDF, même scannés grâce à l'OCR) et découpe le catalogue en offres.
- **Classe les sujets** les plus proches de ton profil, avec une note sur 100 expliquée en quatre parties : compétences demandées, projet le plus proche, niveau de formation, compétences appréciées.
- **Montre pour chaque sujet** ce que tu as déjà (avec la phrase de ton CV qui le prouve), ce qui est proche et ce qui te manque.
- **Tient compte de ce que ton CV ne dit pas** : tu ajoutes un projet ou une compétence oubliée, et la note se met à jour.
- **Donne un conseil concret** pour combler chaque lacune, à la demande.
- **Prépare l'entretien** : une quinzaine de questions (ou environ 34 en version complète), chacune avec la raison pour laquelle on te la pose et une piste de réponse tirée de ton CV.
- **Répond à tes questions** dans un chat, en choisissant seul l'action à faire : rechercher, analyser, comparer, préparer un entretien ou compléter ton dossier.

<p>
  <img src="docs/captures/entretien.png" alt="Préparation de l'entretien" width="68%">
  <img src="docs/captures/mobile.png" alt="Affichage sur téléphone" width="25%">
</p>

## Comment ça marche

```mermaid
flowchart LR
    CV[CV en PDF] --> L[Lecture PDF<br/>PyMuPDF + OCR Tesseract]
    PB[PFE book en PDF] --> L
    L --> D[Découpage<br/>en offres]
    D --> E[Embeddings<br/>bge-m3]
    E --> F[(Index FAISS<br/>1 vecteur par offre)]
    L --> P[Profil :<br/>CV + compléments]
    P --> R{Recherche}
    F --> R
    R --> C[Comparaison<br/>des compétences]
    C --> N[Note calculée<br/>+ preuves]
    N --> UI[Interface Streamlit]
    UI --> LLM[LLM gemma3<br/>via Ollama]
    LLM --> X[Conseils, entretien,<br/>réponses du chat]
```

1. **Indexation.** Le PFE book est découpé en offres (par leurs références, comme « PFE-01 » ou « Sujet 3 », ou par le LLM si le catalogue n'en a pas). Chaque offre devient un vecteur `bge-m3` dans un index FAISS (`IndexFlatIP`, vecteurs normalisés, donc similarité cosinus).
2. **Présélection.** Ton profil sert de requête : FAISS retrouve les offres les plus proches.
3. **Comparaison.** Pour chaque offre, les compétences demandées sont comparées à ton profil : mot exact, puis synonyme (par exemple, scikit-learn prouve « machine learning »), puis compétence proche selon `bge-m3`.
4. **Note.** Le code calcule la note : compétences demandées /50, projet le plus proche /20, niveau de formation /15, compétences appréciées /15.
5. **Rédaction.** Le LLM n'intervient que pour rédiger : conseils, questions d'entretien, comparaisons et réponses du chat.

### Limiter les erreurs du LLM

Les petits modèles locaux inventent facilement. L'agent ne les laisse donc pas juger seuls :

- **la recherche se fait sans LLM** par défaut : un dictionnaire d'environ 200 technologies repère les compétences, ce qui prend quelques secondes ;
- en analyse approfondie, le LLM **extrait** les compétences, et le code **vérifie** que chacune est vraiment écrite dans le texte avant de l'utiliser ;
- **la note est calculée par le code**, donc reproductible et explicable ;
- chaque point fort est affiché avec **la phrase du CV qui le prouve** ;
- température 0 et graine fixe : la même question donne la même réponse.

## Technologies

| Rôle | Outil |
|---|---|
| LLM local | `gemma3:4b` (ou `gemma3:12b`) servi par [Ollama](https://ollama.com) |
| Embeddings | `bge-m3` (multilingue, adapté au français) |
| Base vectorielle | FAISS |
| Lecture des PDF | PyMuPDF, et Tesseract pour les pages scannées |
| Interface | Streamlit |

## Lancer le projet

### Sur Kaggle ou Google Colab (avec GPU)

1. Importe `Agent_PFE_RAG.ipynb`.
2. Active un GPU (sur Kaggle : *Accelerator : GPU T4* et *Internet : On*).
3. Exécute les cellules dans l'ordre, puis ouvre le lien `trycloudflare.com` affiché à la fin.

Le notebook installe tout : Ollama, les modèles, Tesseract, les exemples et l'application.

### En local

Prérequis : Python 3.10 ou plus, [Ollama](https://ollama.com/download) et Tesseract (avec la langue française).

```bash
# Modèles
ollama pull gemma3:4b
ollama pull bge-m3

# Tesseract (Ubuntu / Debian)
sudo apt-get install tesseract-ocr tesseract-ocr-fra

# Dépendances Python
pip install -r requirements.txt

# CV et PFE book d'exemple (facultatif)
python generer_exemples.py

# Lancement
streamlit run app.py
```

Sous Windows, installe Tesseract avec [l'installateur de UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) et coche la langue française.

L'adresse d'Ollama peut être changée avec la variable d'environnement `OLLAMA_URL` (par défaut `http://127.0.0.1:11434`).

## Essayer

Dans l'application, prends le CV et le PFE book d'exemple, puis :

1. clique sur **Trouver les sujets faits pour moi** ;
2. ajoute dans ton dossier « Projet de classe : agent IA RAG avec Ollama, FAISS et Streamlit » et relance : la note du sujet « Chatbot RAG » augmente ;
3. ouvre **Préparer l'entretien** pour le premier sujet ;
4. dans **Poser une question**, essaie « Compare PFE-01 et PFE-08 ».

Le CV et le PFE book d'exemple sont entièrement fictifs.

## Structure du dépôt

```
app.py                  Application Streamlit (agent, RAG, interface)
Agent_PFE_RAG.ipynb     Notebook pour Kaggle ou Colab (installation, lancement, mesures)
generer_exemples.py     Crée un CV et un PFE book fictifs dans exemples/
exemples/               CV et PFE book d'exemple
.streamlit/config.toml  Thème de l'interface
docs/captures/          Captures d'écran
```

## Limites

- Une technologie absente du dictionnaire (`VOCABULAIRE` dans `app.py`) n'est pas repérée en analyse rapide.
- Les seuils de similarité (`SEUIL_PROCHE`, `SIM_PROJET_MIN`, `SIM_PROJET_MAX`) sont à calibrer avec la section 8 du notebook.
- L'OCR peut se tromper sur les mises en page complexes.
- Les pistes de réponse de l'entretien restent générées par un LLM : à relire avant l'entretien.
- La précision n'a été mesurée que sur les données d'exemple, pas sur un grand jeu de test.

## Confidentialité

Tout tourne en local : le CV est lu par la session et envoyé uniquement au serveur Ollama de cette session. Aucun service externe n'est utilisé pour l'analyse.
