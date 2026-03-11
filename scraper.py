import os
import requests
from bs4 import BeautifulSoup
import time
import urllib3

# Supprimer les avertissements de sécurité liés au SSL non vérifié
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Dossier de sauvegarde
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# Exemples de procédures à scraper sur idarati.ma (les vrais liens changent souvent)
PROCEDURES = {
    "cnie": "https://www.idarati.ma/procedures/cnie",
    "passeport_biometrique": "https://www.idarati.ma/procedures/passeport",
    "permis_conduire": "https://www.idarati.ma/procedures/permis",
    "carte_grise": "https://www.idarati.ma/procedures/cartegrise",
    "acte_naissance": "https://www.idarati.ma/procedures/naissance",
    "acte_mariage": "https://www.idarati.ma/procedures/mariage",
    "casier_judiciaire": "https://www.idarati.ma/procedures/casier",
    "fiche_anthropometrique": "https://www.idarati.ma/procedures/fiche",
    "certificat_residence": "https://www.idarati.ma/procedures/residence",
    "legalisation_signature": "https://www.idarati.ma/procedures/legalisation",
    "copie_conforme": "https://www.idarati.ma/procedures/copieconforme",
    "certificat_vie": "https://www.idarati.ma/procedures/vie",
    "certificat_celibat": "https://www.idarati.ma/procedures/celibat",
    "registre_commerce": "https://www.idarati.ma/procedures/rc",
    "amo_tadhamoun": "https://www.idarati.ma/procedures/amo"
}

# Textes de substitution enrichis pour couvrir tous les besoins des citoyens (Base de données RAG hors-ligne massive)
FALLBACK_TEXTS = {
    "cnie": "Procédure : CNIE (Carte Nationale d'Identité Électronique)\n## Pièces requises\n- Un extrait d'acte de naissance (version intégrale) récent de moins de 6 mois.\n- Un certificat de résidence récent (délivré par le Moqaddem/Police).\n- 4 photos d'identité récentes avec un fond gris, de face, sans lunettes noires.\n- L'ancienne carte nationale en cas de renouvellement.\n- Un timbre fiscal de 75 DHS.",
    "passeport_biometrique": "Procédure : PASSEPORT BIOMETRIQUE\n## Pièces requises\n- Le formulaire de demande rempli en ligne, imprimé et signé.\n- Une copie de la CNIE en cours de validité.\n- Un timbre fiscal de 300 DHS.\n- En cas de renouvellement, présenter l'ancien passeport ou une déclaration de perte/vol délivrée par la police.",
    "permis_conduire": "Procédure : PERMIS DE CONDUIRE (Renouvellement ou Duplicata)\n## Pièces requises\n- L'imprimé spécial dûment renseigné et signé (téléchargeable en ligne).\n- Preuve de paiement des droits (souvent 400 DHS).\n- Certificat médical d'aptitude à la conduite (moins de 3 mois).\n- Photocopie légalisée de la CNIE.\n- 2 photos d'identité récentes.\n- L'ancien permis (si renouvellement) ou déclaration de perte/vol.",
    "carte_grise": "Procédure : CARTE GRISE (Mutation / Changement de propriétaire)\n## Pièces requises\n- Demande sur imprimé spécial signée par le vendeur et l'acheteur (légalisée).\n- L'ancienne carte grise originale barrée.\n- Acte de vente légalisé.\n- Photocopie légalisée de la CNIE de l'acheteur.\n- Quittance de paiement des taxes (droits de mutation).",
    "acte_naissance": "Procédure : ACTE DE NAISSANCE (Extrait ou Copie Intégrale)\n## Pièces requises\n- Présentation du Livret de famille (Hala Madaniya) original.\n- Si la demande est faite par une tierce personne, une procuration peut être exigée.\n- L'acte peut désormais être commandé en ligne via watiqa.ma et reçu par courrier.",
    "acte_mariage": "Procédure : ACTE DE MARIAGE (AAdoul)\n## Pièces requises\n- Certificat administratif de fiançailles (Khotouba) délivré par l'arrondissement.\n- Extrait d'acte de naissance des deux futurs époux.\n- Certificat médical prénuptial.\n- Photocopie des CNIE.\n- Si l'un des conjoints est divorcé: copie de l'acte de divorce (Talaq).",
    "casier_judiciaire": "Procédure : CASIER JUDICIAIRE (Extrait du registre)\n## Pièces requises\n- Photocopie de la CNIE.\n- Timbre fiscal de 10 DHS.\n- Fait au tribunal de première instance du lieu de naissance de l'intéressé. (Demande possible en ligne via casierjudiciaire.justice.gov.ma).",
    "fiche_anthropometrique": "Procédure : FICHE ANTHROPOMETRIQUE\n## Pièces requises\n- Imprimé de la demande.\n- Photocopie de la CNIE.\n- Timbre fiscal de 30 DHS.\n- S'obtient au commissariat de police de l'arrondissement de résidence.",
    "certificat_residence": "Procédure : CERTIFICAT DE RESIDENCE (Chahadat Soukna)\n## Pièces requises\n- Facture récente d'eau, d'électricité ou de téléphone au nom du demandeur (ou contrat de bail légalisé).\n- Photocopie de la CNIE.\n- Attestation de l'autorité locale (Moqaddem).",
    "legalisation_signature": "Procédure : LEGALISATION DE SIGNATURE (Mokata3a / Al-moqata3a)\n## Pièces requises\n- Le document original à légaliser.\n- Présence obligatoire de l'intéressé muni de sa CNIE originale en cours de validité.\n- Redevance de 2 DHS par page légalisée (timbre communal).",
    "copie_conforme": "Procédure : COPIE CONFORME (Moutabakat Al-Asl)\n## Pièces requises\n- Le document original.\n- Les photocopies à certifier.\n- CNIE en cours de validité.\n- Redevance de 2 DHS par document (timbre communal).",
    "certificat_vie": "Procédure : CERTIFICAT DE VIE\n## Pièces requises\n- Présence de la personne concernée.\n- Photocopie de la carte nationale d'identité (CNIE).\n- Parfois, le livret de famille est demandé.",
    "certificat_celibat": "Procédure : CERTIFICAT DE CELIBAT\n## Pièces requises\n- Témoignage écrit de 2 témoins inscrits dans la même circonscription.\n- Photocopie des CNIE du demandeur et des deux témoins.\n- Enquête du Moqaddem.\n- Délivré par l'arrondissement (annexe administrative).",
    "registre_commerce": "Procédure : INSCRIPTION AU REGISTRE DE COMMERCE (Création d'entreprise)\n## Pièces requises\n- Certificat négatif (Nom de l'entreprise).\n- Statuts de la société signés et légalisés.\n- Attestation de blocage du capital (si SARL).\n- Enregistrement des impôts (Patente / Identifiant Fiscal).\n- Contrat de bail ou certificat de domiciliation.",
    "amo_tadhamoun": "Procédure : AMO TADHAMOUN (Ancien RAMED)\n## Pièces requises\n- Inscription préalable au RNP (Registre National de la Population) pour obtenir l'IDCS.\n- Inscription au RSU (Registre Social Unifié) pour évaluer l'indice socio-économique.\n- Dépôt de la demande d'AMO Tadhamoun avec CNIE valide.\n- Se fait au niveau du bureau RSU de l'Annexe Administrative (Mokata3a)."
}

def clean_text(text):
    return ' '.join(text.split())

def scrape_procedure(name, url):
    print(f"Scraping de {name} depuis {url}...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "fr-FR,fr;q=0.9,ar;q=0.8",
    }
    
    final_text = ""
    try:
        response = requests.get(url, headers=headers, verify=False, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        extracted_content = [f"Procédure : {name.replace('_', ' ').upper()}"]
        
        elements = soup.find_all(['h1', 'h2', 'h3', 'ul', 'p'])
        for el in elements:
            if el.name in ['h1', 'h2', 'h3']:
                title = clean_text(el.get_text())
                if title:
                    extracted_content.append(f"\n## {title}")
            elif el.name == 'ul':
                for li in el.find_all('li', recursive=False):
                    item = clean_text(li.get_text())
                    if item:
                        extracted_content.append(f"- {item}")
            elif el.name == 'p':
                paragraph = clean_text(el.get_text())
                if paragraph:
                    extracted_content.append(f"{paragraph}")
        
        final_text = "\n".join(extracted_content)
        
    except Exception as e:
        print(f"⚠️ Impossible de récupérer les données depuis le web ({e}). Utilisation du texte de secours.")
        final_text = FALLBACK_TEXTS.get(name, f"Aucune information pour {name}.")

    if len(final_text.strip()) < 50:
        print(f"⚠️ Attention : Très peu de contenu pour {name}.")
        final_text = FALLBACK_TEXTS.get(name, final_text)
        
    file_path = os.path.join(DATA_DIR, f"{name}.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(final_text)
        
    print(f"✔️ Données sauvegardées dans {file_path}")

if __name__ == "__main__":
    print("Démarrage de l'extracteur Nqra lik...")
    for proc_name, proc_url in PROCEDURES.items():
        scrape_procedure(proc_name, proc_url)
        time.sleep(1)
    print("Extraction terminée.")
