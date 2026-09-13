## Vision du Projet : Nqra lik (نقرأ ليك) 🇲🇦
Nqra lik est une solution technologique inclusive conçue pour briser la barrière de l'analphabétisme et du handicap visuel au Maroc. Le projet transforme la complexité des portails administratifs en un dialogue vocal simple, bienveillant et 100% en Darija.
## L'Agent IA : "L'Assistant Administratif Augmenté"
Cet agent autonome ne se contente pas de discuter : il navigue, extrait et restitue l'information officielle pour le compte de l'utilisateur.

### Le Cycle de Fonctionnement (Workflow)
Entrée Vocale (Input) : L'utilisateur exprime son besoin naturellement en Darija (ex: "Bghit n'saweb l'passeport"). L'IA utilise un modèle de Speech-To-Text (Gemini 1.5 Flash) pour comprendre parfaitement l'accent et le vocabulaire marocain.
Navigation et Extraction (Action) : L'agent identifie la procédure et utilise un outil de Web Scraping pour consulter en temps réel les portails officiels comme Idarati.ma. Il extrait la liste exacte des documents requis (photos, timbres, copies conformes) en respectant la Loi 55.19.
Restitution Vocale (Output) : L'agent transforme instantanément la liste technique en une réponse audio claire en Darija. L'utilisateur écoute ses instructions sans avoir à déchiffrer des pages web complexes.
Trace Écrite Instantanée (Suivi) : Pour garantir que l'information ne soit pas oubliée, l'agent affiche automatiquement un récapitulatif sous forme audio  en Darija simple directement dans l'interface de conversation. Cette trace permet à l'utilisateur de s'y référer à tout moment ou de montrer l'écran à un proche pour se faire aider.
## Pourquoi cet Agent est-il révolutionnaire ?
Accessibilité Radicale : Il rend l'administration marocaine accessible à 100% des citoyens, quel que soit leur niveau d'instruction ou leur handicap visuel.
Souveraineté Linguistique : La Darija est au cœur de l'expérience, facilitant l'interaction et renforçant la confiance de l'utilisateur.
Fiabilité Légale : L'IA ne "génère" pas les règles, elle les récupère à la source officielle, protégeant ainsi l'utilisateur contre les erreurs ou les demandes abusives.  je veux donner ce fichier text au antigravity ajoute moi les etapes en détail un peu de ce qui doit etre des fichiers de l extraction des données a partir du web de tout ce qu il fallait faire car avec un premier essai on n a pas pu voir un résutlat

1. Structure des dossiers de votre projet
Créez un dossier propre pour ne pas mélanger les scripts et les données :

/nqra_lik

scraper.py (Pour extraire les données d'Idarati.ma)

database_builder.py (Pour transformer le texte en vecteurs/RAG)

app.py (L'interface et le cerveau de l'agent)

/data (Dossier où vous stockerez les fichiers .txt ou .json extraits)

/vector_db (Dossier où ChromaDB stockera votre indexation)

2. Étape d'Extraction : Le Scraper (Le fichier scraper.py)
Le problème classique d'Idarati.ma est que le contenu peut être structuré en tableaux complexes.

Ce que doit faire votre fichier :

Cibler les URLs : Créer une liste de liens (ex: https://www.idarati.ma/procedures/cnie).

Nettoyer le HTML : Utiliser BeautifulSoup pour ne garder que les balises <h2> (titres des étapes) et <ul>/<li> (listes de documents).

Sauvegarde propre : Enregistrer chaque procédure dans un fichier .txt séparé dans le dossier /data.

Conseil technique : Si le site bloque les requêtes simples, ajoutez des "Headers" dans votre code pour simuler un vrai navigateur Chrome.

3. Étape de RAG : L'Indexation (Le fichier database_builder.py)
C'est ici que vous préparez la mémoire de l'IA. Si vous n'avez pas eu de résultat, c'est que cette étape a sauté.

Les étapes du code :

Loaders : Le script lit tous les fichiers .txt créés par le scraper.

Splitting : On découpe le texte. Pour les procédures administratives, utilisez un RecursiveCharacterTextSplitter.

Embeddings : Vous utilisez un modèle gratuit (comme sentence-transformers/all-MiniLM-L6-v2) pour transformer le texte en chiffres.

Storage : On enregistre tout dans le dossier /vector_db.

4. Étape de l'Agent : Le Cerveau (Le fichier app.py)
C'est le fichier qui lie tout. Il doit :

Écouter : Recevoir l'audio via votre interface.

Transcrire : Utiliser Gemini pour transformer l'audio en texte.

Chercher : Interroger la /vector_db pour trouver la procédure correspondante.

Reformuler : Envoyer les infos trouvées à Llama 3.3 avec un "Prompt" spécifique : "Réponds en Darija simple, point par point, comme si tu parlais à un grand-parent."

Parler : Envoyer le texte à votre moteur TTS.

5. Pourquoi votre premier essai a pu échouer ? (Checklist)
Le Scraping était vide : Vérifiez si vos fichiers dans /data contiennent bien du texte et non des pages blanches ou des messages d'erreur du site.

Problème de Langue : Si vous indexez en Arabe classique mais que vous cherchez en Darija, le RAG peut rater la cible.

Solution : Demandez à l'IA de traduire la requête de l'utilisateur de Darija vers l'Arabe classique avant de chercher dans la base de données.

Chemins de fichiers : Assurez-vous que Python pointe vers les bons dossiers /data et /vector_db.