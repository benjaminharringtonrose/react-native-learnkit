"""Trains the Messages tab's model: a support inbox's message router, on
synthetic messages.

    python scripts/train_message_model.py   # from example-expo/

models/messages.lk.json is a TfidfVectorizer (words and word pairs,
sublinear term frequencies) and a LogisticRegression. It sorts a message
into billing, delivery, account, feedback or spam. The messages are in
English, Spanish, French and German, with some Japanese, accents, capitals
and emoji, so the app's lowercasing and word splitting are exercised as well
as the arithmetic.

The file embeds a parity sample (held-out messages and some written by
hand), which the app checks with selfTest() on launch. Seeded, so the file
comes out the same every run with the same scikit-learn.
"""

from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from learnkit_export import export

OUT = Path(__file__).resolve().parent.parent / "models"

# Phrases that say what a message is about, per class and language.
TOPICS = {
    "billing": [
        "I was charged twice this month", "my card was declined", "please send a refund",
        "the invoice amount is wrong", "why did my subscription price go up", "cancel the payment",
        "me cobraron dos veces", "necesito un reembolso", "la factura está mal",
        "j'ai été débité deux fois", "je voudrais un remboursement", "la facture est fausse",
        "die Rechnung ist falsch", "ich wurde doppelt belastet", "bitte erstatten Sie den Betrag",
        "請求が二重になっています", "返金をお願いします",
    ],
    "delivery": [
        "where is my order", "the package hasn't arrived", "tracking number doesn't work",
        "the parcel came damaged", "delivery is late again", "the courier left it at the wrong address",
        "¿dónde está mi pedido?", "el paquete no ha llegado", "la entrega llegó dañada",
        "où est ma commande", "le colis n'est pas arrivé", "livraison en retard",
        "wo ist meine Bestellung", "das Paket ist nicht angekommen", "Lieferung beschädigt",
        "荷物が届きません", "注文はいつ届きますか",
    ],
    "account": [
        "I can't log in", "reset my password", "my account is locked",
        "change the email on my account", "two-factor code never arrives", "delete my account please",
        "no puedo iniciar sesión", "olvidé mi contraseña", "mi cuenta está bloqueada",
        "je n'arrive pas à me connecter", "mot de passe oublié", "mon compte est bloqué",
        "ich kann mich nicht anmelden", "Passwort zurücksetzen", "mein Konto ist gesperrt",
        "ログインできません", "パスワードを忘れました",
    ],
    "feedback": [
        "love the new update", "the app is great", "please add dark mode",
        "the new design is confusing", "thanks for the quick help", "would be nice to export to CSV",
        "me encanta la aplicación", "gracias por la ayuda", "sería genial un modo oscuro",
        "j'adore l'application", "merci pour votre aide", "le nouveau design est déroutant",
        "tolle App", "danke für die schnelle Hilfe", "bitte einen Dunkelmodus hinzufügen",
        "アプリが大好きです", "ありがとうございます",
    ],
    "spam": [
        "you have WON a free iPhone", "click here to claim your prize", "cheap pills no prescription",
        "earn $5000 a week from home", "limited offer act now", "crypto investment guaranteed returns",
        "¡GANASTE un premio!", "haz clic aquí ahora", "dinero fácil desde casa",
        "vous avez gagné un cadeau", "cliquez ici maintenant", "offre exceptionnelle",
        "Sie haben gewonnen", "jetzt klicken und Geld verdienen", "GRATIS Gewinnspiel",
        "当選おめでとうございます", "今すぐクリック",
    ],
}

# Words any message might have, which say nothing about its class.
OPENERS = ["Hi", "Hello", "Hola", "Bonjour", "Hallo", "Hey team", "Dear support", "こんにちは", "", "", ""]
FILLERS = [
    "thanks", "please help", "asap", "it's urgent", "por favor", "merci", "danke", "again", "today",
    "order #4471", "since Monday", "on my iPhone", "on Android", "😡", "🙏", "😍", "🎉", "!!", "...",
]
CLOSERS = ["Thanks", "Best", "Saludos", "Cordialement", "Grüße", "よろしくお願いします", "", "", ""]


def message(rng, label):
    topics = TOPICS[label]
    parts = [rng.choice(OPENERS)]
    for phrase in rng.choice(topics, size=rng.integers(1, 3), replace=False):
        parts.append(phrase)
        if rng.random() < 0.5:
            parts.append(rng.choice(FILLERS))
    # Now and then a phrase from another class, so the classes overlap.
    if rng.random() < 0.15:
        other = rng.choice([c for c in TOPICS if c != label])
        parts.append(rng.choice(TOPICS[other]))
    parts.append(rng.choice(CLOSERS))
    text = " ".join(p for p in parts if p)
    if rng.random() < 0.1:
        text = text.upper()
    return text


def messages(n, rng):
    labels = rng.choice(list(TOPICS), size=n, p=[0.22, 0.26, 0.2, 0.14, 0.18])
    return [message(rng, label) for label in labels], labels


# Messages written by hand for the sample, beside the held-out ones.
WRITTEN = [
    "Where is my order? It's been two weeks 😡",
    "Mi contraseña no funciona y no puedo entrar",
    "Remboursement SVP, j'ai payé deux fois !!",
    "ÜBERWEISUNG FEHLGESCHLAGEN, Rechnung prüfen",
    "注文した荷物が届きません",
    "CONGRATULATIONS you WON a FREE cruise, click now",
    "Love the app, but please add dark mode 🙏",
    "",
    "asdf qwerty",
]


def main():
    rng = np.random.default_rng(7)
    texts, labels = messages(6000, rng)
    train_texts, train_labels, held_out = texts[:5000], labels[:5000], texts[5000:]
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3),
        LogisticRegression(max_iter=2000),
    ).fit(train_texts, train_labels)
    print(f"accuracy on held-out messages: {model.score(held_out, labels[5000:]):.3f}")
    print(f"vocabulary: {len(model[0].vocabulary_)} terms")
    OUT.mkdir(exist_ok=True)
    export(model, OUT / "messages.lk.json", sample=held_out[:40] + WRITTEN, text_feature="message")
    print(f"messages.lk.json: {(OUT / 'messages.lk.json').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
