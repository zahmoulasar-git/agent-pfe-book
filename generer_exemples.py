"""Génère un CV étudiant et un PFE book fictifs (PDF) dans le dossier exemples/.
Toutes les entreprises, personnes et offres sont inventées."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

OFFRES = [
    ("PFE-01", "Chatbot RAG pour le support client", "NovaTech Solutions", "Tunis",
     "Concevoir un assistant conversationnel capable de répondre aux questions des clients à partir de "
     "la documentation interne (manuels, FAQ). Le stagiaire mettra en place une chaîne RAG : découpage "
     "des documents, embeddings, base vectorielle et génération de réponses par un LLM open source.",
     "Python, LLM (Llama, Mistral), RAG, FAISS ou ChromaDB, LangChain, FastAPI, Docker",
     "Élève ingénieur en informatique ou data science. Bonnes bases en Python et en NLP. "
     "Une expérience avec les LLM est un plus."),
    ("PFE-02", "Application mobile de suivi de livraisons", "FastDeliv", "Sfax",
     "Développer une application mobile permettant aux clients de suivre leurs colis en temps réel et "
     "aux livreurs de gérer leurs tournées. Intégration d'une carte et de notifications.",
     "Flutter, Dart, Firebase, Google Maps API, API REST",
     "Étudiant(e) en génie logiciel. Connaissance de Flutter ou d'un framework mobile."),
    ("PFE-03", "Détection des maladies de l'olivier par vision par ordinateur", "SmartAgri TN", "Sfax",
     "Entraîner un modèle de deep learning capable de reconnaître les maladies des feuilles d'olivier "
     "à partir de photos prises par les agriculteurs, puis l'intégrer dans une petite application web.",
     "Python, PyTorch ou TensorFlow, CNN, OpenCV, augmentation de données, Flask",
     "Élève ingénieur en IA ou data science. Bases solides en deep learning."),
    ("PFE-04", "Plateforme e-learning", "EduWeb", "Sousse",
     "Concevoir et développer une plateforme de cours en ligne avec gestion des utilisateurs, "
     "vidéos, quiz et suivi de la progression des apprenants.",
     "React, Node.js (NestJS), PostgreSQL, Docker, Git",
     "Étudiant(e) en informatique, à l'aise avec le développement web full-stack JavaScript."),
    ("PFE-05", "Tableau de bord BI des ventes", "RetailPlus", "Tunis",
     "Mettre en place un entrepôt de données et des tableaux de bord pour suivre les ventes des magasins. "
     "Automatisation des flux de données avec un outil ETL.",
     "SQL Server, Talend, Power BI, DAX, modélisation en étoile",
     "Étudiant(e) en Business Intelligence ou informatique décisionnelle."),
    ("PFE-06", "Pipeline CI/CD et déploiement Kubernetes", "CloudOps Tunisia", "Tunis",
     "Automatiser la construction, les tests et le déploiement des microservices de l'entreprise, "
     "et mettre en place la supervision.",
     "GitLab CI, Docker, Kubernetes, Terraform, Prometheus, Grafana, Linux",
     "Élève ingénieur en informatique ou réseaux, intérêt pour le DevOps et le cloud."),
    ("PFE-07", "Système IoT de surveillance énergétique", "EnerSmart", "Bizerte",
     "Concevoir un système de capteurs connectés pour mesurer la consommation électrique d'un bâtiment "
     "et afficher les données en temps réel sur un tableau de bord.",
     "ESP32, C/C++, MQTT, Node-RED, InfluxDB, Grafana",
     "Étudiant(e) en systèmes embarqués ou électronique."),
    ("PFE-08", "Analyse de sentiments des avis clients (français et arabe)", "DataWave", "Tunis",
     "Collecter des avis clients, les nettoyer, puis entraîner des modèles de classification de "
     "sentiments. Comparer une approche classique (TF-IDF + scikit-learn) et une approche Transformers. "
     "Exposer le meilleur modèle via une API.",
     "Python, Pandas, scikit-learn, NLP, Transformers (BERT), Flask, SQL",
     "Élève ingénieur en data science ou informatique. Connaissances en NLP appréciées."),
    ("PFE-09", "Détection d'intrusions réseau par machine learning", "SecureNet", "Tunis",
     "Analyser du trafic réseau et entraîner des modèles capables de détecter des comportements "
     "suspects. Visualisation des alertes dans une interface.",
     "Python, scikit-learn, Wireshark, réseaux TCP/IP, cybersécurité",
     "Élève ingénieur en informatique ou réseaux et sécurité."),
    ("PFE-10", "Application web de gestion RH", "HRsoft", "Monastir",
     "Développer une application de gestion des congés, des absences et des fiches employés, "
     "avec tableaux de bord pour les managers.",
     "Python, Django, PostgreSQL, Bootstrap, API REST, Git",
     "Étudiant(e) en informatique, bases en Python et en développement web."),
]

CV = {
    "nom": "Ines Mansour",
    "titre": "Élève ingénieure en informatique — 3e année, option Data Science",
    "sections": {
        "Profil": "Étudiante en dernière année du cycle ingénieur, à la recherche d'un stage de PFE "
                  "en data science ou en intelligence artificielle.",
        "Formation": ["2024 – 2027 : Cycle ingénieur en informatique, option Data Science.",
                      "2022 – 2024 : Classes préparatoires (mathématiques et physique)."],
        "Projets": [
            "Chatbot de FAQ pour l'université : Python, Flask, classification des questions avec TF-IDF "
            "et scikit-learn.",
            "Prédiction du départ des clients (churn) : Pandas, scikit-learn, visualisation avec Matplotlib.",
            "Application mobile de gestion de tâches : Flutter et Firebase (projet de semestre).",
        ],
        "Expérience": ["Été 2025 (1 mois) : stage d'été dans une PME, automatisation de rapports Excel "
                       "avec Python (Pandas)."],
        "Compétences": "Python, Pandas, scikit-learn, SQL (MySQL), Flask, HTML/CSS, Git, Flutter (bases), "
                       "notions de Docker.",
        "Langues": "Arabe (maternelle), français (courant), anglais (B2).",
        "Activités": "Membre du club robotique de l'école, organisation d'un hackathon.",
    },
}


def generer(dossier="exemples"):
    os.makedirs(dossier, exist_ok=True)
    st = getSampleStyleSheet()

    # --- PFE book ---
    doc = SimpleDocTemplate(os.path.join(dossier, "PFE_Book_2026.pdf"), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm)
    el = [Paragraph("PFE Book 2026", st["Title"]),
          Paragraph("Catalogue des sujets de projets de fin d'études proposés par nos entreprises "
                    "partenaires. Les étudiants intéressés envoient leur CV en indiquant la référence du sujet.",
                    st["Normal"]),
          Spacer(1, 12), Paragraph("Sommaire", st["Heading2"])]
    for ref, titre, ent, *_ in OFFRES:
        el.append(Paragraph(f"{ref} : {titre} ({ent})", st["Normal"]))
    el.append(PageBreak())
    for ref, titre, ent, lieu, desc, tech, profil in OFFRES:
        el += [Paragraph(f"{ref} : {titre}", st["Heading2"]),
               Paragraph(f"<b>Entreprise :</b> {ent} — {lieu}", st["Normal"]),
               Paragraph(f"<b>Description :</b> {desc}", st["Normal"]),
               Paragraph(f"<b>Technologies :</b> {tech}", st["Normal"]),
               Paragraph(f"<b>Profil recherché :</b> {profil}", st["Normal"]),
               Paragraph("<b>Durée :</b> 4 à 6 mois, à partir de février 2027.", st["Normal"]),
               Spacer(1, 14)]
    doc.build(el)

    # --- CV étudiante ---
    doc = SimpleDocTemplate(os.path.join(dossier, "CV_Ines_Mansour.pdf"), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm)
    el = [Paragraph(CV["nom"], st["Title"]), Paragraph(CV["titre"], st["Heading3"]),
          Paragraph("Email : prenom.nom@exemple.tn — Tunisie", st["Normal"]), Spacer(1, 10)]
    for section, contenu in CV["sections"].items():
        el.append(Paragraph(section, st["Heading2"]))
        for ligne in (contenu if isinstance(contenu, list) else [contenu]):
            el += [Paragraph(ligne, st["Normal"]), Spacer(1, 3)]
    doc.build(el)
    print(f"Exemples générés dans {dossier}/ : PFE_Book_2026.pdf ({len(OFFRES)} sujets) et CV_Ines_Mansour.pdf")


if __name__ == "__main__":
    generer()
