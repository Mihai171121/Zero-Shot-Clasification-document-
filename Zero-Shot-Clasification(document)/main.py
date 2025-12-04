from transformers import pipeline

# 2.1 Zero-shot Classification
# Load a zero-shot classification pipeline.
# Using a multilingual model for German/English support.
classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-mnli-fever-anli"
)

# 2.2 Support 5 Document Types
candidate_labels = ["invoice", "contract", "email", "form", "report"]
german_candidate_labels = ["Rechnung", "Vertrag", "E-Mail", "Formular", "Bericht"]


def classify_document(document_text: str, language: str = "en"):
    """
    Classifies a document using zero-shot learning and provides confidence scores.

    Args:
        document_text (str): The text content of the document.
        language (str): The language of the document ("en" for English, "de" for German).

    Returns:
        dict: A dictionary containing the classification results, including labels, scores,
              and the predicted class.
    """
    if language == "de":
        labels_to_use = german_candidate_labels
    else:  # Default to English
        labels_to_use = candidate_labels

    # Perform zero-shot classification
    # The 'multi_label=True' argument can be used if a document could potentially belong
    # to multiple categories, but for this task, we assume single label classification.
    # We will get scores for each label.
    result = classifier(document_text, labels_to_use, multi_label=False)

    # 2.3 Confidence Scoring & Predicted Class
    # The result object contains 'labels' and 'scores'.
    # The labels are ordered by their confidence score in descending order.
    predicted_class = result["labels"][0]
    confidence_score = result["scores"][0]

    return {
        "predicted_class": predicted_class,
        "confidence_score": confidence_score,
        "all_labels": result["labels"],
        "all_scores": result["scores"],
    }


# --- Testing with Sample Documents ---

# English Samples
doc_en_invoice = """
Invoice #2023-001
Date: 2023-10-26
Client: Acme Corp.
Amount Due: $1,250.00
Description: Software Development Services
"""

doc_en_contract = """
This Agreement is made on October 26, 2023, between Party A and Party B.
Party A agrees to provide consulting services to Party B under the terms and conditions herein.
"""

doc_en_email = """
Subject: Meeting Reminder
Hi John,
Just a quick reminder about our meeting tomorrow at 10 AM.
Best,
Sarah
"""

doc_en_form = """
Application Form
Name: [           ]
Address: [         ]
Date of Birth: [      ]
"""

doc_en_report = """
Q3 Financial Report 2023
Overview of performance. Revenue increased by 15% compared to Q2.
Detailed analysis of market trends.
"""

# German Samples
doc_de_invoice = """
Rechnung Nr. 2023-002
Datum: 26.10.2023
Kunde: Müller GmbH
Betrag fällig: 750,00 €
Leistung: IT-Beratung
"""

doc_de_contract = """
Dieser Vertrag wird am 26. Oktober 2023 zwischen Partei A und Partei B geschlossen.
Partei A verpflichtet sich, Beratungsleistungen für Partei B gemäß den hierin enthaltenen Bedingungen zu erbringen.
"""

doc_de_email = """
Betreff: Besprechungserinnerung
Hallo Max,
Nur eine kurze Erinnerung an unser Treffen morgen um 10 Uhr.
Viele Grüße,
Anna
"""

doc_de_form = """
Antragsformular
Name: [           ]
Adresse: [         ]
Geburtsdatum: [      ]
"""

doc_de_report = """
Q3 Finanzbericht 2023
Übersicht der Leistung. Der Umsatz stieg im Vergleich zum Q2 um 15%.
Detaillierte Analyse der Markttrends.
"""

print("--- English Document Classification ---")
print("\nInvoice:")
print(classify_document(doc_en_invoice, language="en"))
print("\nContract:")
print(classify_document(doc_en_contract, language="en"))
print("\nEmail:")
print(classify_document(doc_en_email, language="en"))
print("\nForm:")
print(classify_document(doc_en_form, language="en"))
print("\nReport:")
print(classify_document(doc_en_report, language="en"))

print("\n--- German Document Classification ---")
print("\nRechnung:")
print(classify_document(doc_de_invoice, language="de"))
print("\nVertrag:")
print(classify_document(doc_de_contract, language="de"))
print("\nE-Mail:")
print(classify_document(doc_de_email, language="de"))
print("\nFormular:")
print(classify_document(doc_de_form, language="de"))
print("\nBericht:")
print(classify_document(doc_de_report, language="de"))