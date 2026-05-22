# CV EXAM — Système de Vision par Ordinateur
## Flask + OpenCV + MediaPipe

---

## Installation & Lancement

```bash
# 1. Cloner / extraire le projet
cd Projet_Pointage_Fatima_Nguenar_Diouf

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer l'application
python app.py

# 4. Ouvrir dans le navigateur
http://localhost:5000
```

---

## Modules

### 1. Interface de Pointage (`/attendance`)
- Détection des visages via **MediaPipe FaceDetection**
- Reconnaissance par **OpenCV LBPH** (Local Binary Patterns Histograms)
- Validation par **geste main levée** (poignet au-dessus de 45% de la hauteur)
- **Anti-spam** : cooldown de 10 secondes entre deux pointages
- **Bouton de réinitialisation** de la liste
- **Liveness check** intégré (anti-photo)

### 2. Interface de Comptage (`/count`)
- Détection en temps réel du nombre d'étudiants en classe
- Graphique historique (60 dernières secondes)
- Statistiques : max, moyenne, valeur actuelle

### 3. Réalité Augmentée (`/ar`)
- **FaceMesh 468 points** pour détecter la position des yeux
- Dessin de lunettes vectorielles adaptées à chaque visage
- Rotation automatique selon l'inclinaison du visage
- Effet de transparence (verres)

### 4. Liveness Detection (`/liveness`)
- **Algorithme de Laplacien** : variance de texture
  - Photo/écran : variance < 80 → REFUSÉ
  - Visage réel : variance > 80 → ACCEPTÉ
- Combinaison avec la détection de **main levée**
- Bordure rouge/verte pour feedback visuel

### 5. Enregistrement (`/register`)
- Capture via webcam dans le navigateur
- Sauvegarde de crops de visages (100×100px)
- Ré-entraînement automatique du modèle LBPH
- Interface pour voir tous les étudiants enregistrés

---

## 🏗️ Architecture

```
cv_exam/
├── app.py              # Flask app principale
├── requirements.txt
├── faces_db/           # Photos d'entraînement + modèle
│   ├── NomEtudiant_timestamp.jpg
│   ├── model.pkl       # Modèle LBPH sérialisé
│   └── names.json      # Mapping index → nom
└── templates/
    ├── base.html       # Layout commun
    ├── index.html      # Accueil
    ├── attendance.html # Pointage
    ├── count.html      # Comptage
    ├── ar.html         # Réalité augmentée
    ├── liveness.html   # Liveness
    └── register.html   # Enregistrement
```

---

## 🔧 Paramètres ajustables (dans `app.py`)

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `COOLDOWN` | 10s | Délai anti-spam entre deux pointages |
| `conf < 85` | 85 | Seuil de confiance LBPH (plus bas = plus strict) |
| `lap > 80` | 80 | Seuil de liveness (variance Laplacien) |
| `frame_h * 0.45` | 45% | Hauteur minimale pour main levée |

---

## 📋 Déroulement pour un examen

1. **Enregistrer** les étudiants via `/register` (15 photos chacun)
2. Lancer la session de cours
3. Les étudiants se pointent via `/attendance` en levant la main
4. Surveiller le nombre d'étudiants via `/count`
5. Réinitialiser si besoin avec le bouton "Réinitialiser"
