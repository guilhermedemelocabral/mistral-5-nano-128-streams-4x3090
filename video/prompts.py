"""Prompts for the recording: sentence templates x subjects, shuffled with a fixed seed. prompts(n) returns n different ones."""
import random
T = {
 "Write a {} in {} with a short explanation.": (["binary search", "LRU cache", "rate limiter", "CSV parser", "priority queue", "matrix multiply", "trie", "retry decorator", "word counter", "bank account class", "Sudoku solver", "topological sort"], ["Python", "Rust", "Go", "C", "TypeScript", "Java", "Bash", "Ruby"]),
 "Explain {} to {}.": (["black holes", "inflation", "how vaccines work", "public-key cryptography", "tides", "the greenhouse effect", "how a GPU works", "CRISPR", "compound interest", "why the sky is blue", "jet lag", "plate tectonics"], ["a ten-year-old", "a busy lawyer", "a chef", "a retired sailor", "a football coach", "a new programmer"]),
 "Tell a short story about {} set in {}.": (["a lost robot", "two rival bakers", "a lighthouse keeper", "a time-travelling postman", "a shy dragon", "a stolen violin", "the last bookshop", "a storm chaser"], ["Recife", "Tokyo", "a space station", "the Sahara", "Lisbon", "a night train", "1920s Chicago", "the bottom of the sea"]),
 "Me dá uma receita de {} para {}.": (["moqueca", "bolo de rolo", "tapioca recheada", "feijoada leve", "pão de queijo", "cuscuz", "caldinho de feijão", "cartola"], ["duas pessoas", "um almoço de domingo", "quem tem pouco tempo", "uma festa de vinte pessoas", "vegetarianos"]),
 "Explique {} em linguagem simples, com {}.": (["o que é um buraco negro", "como funciona a urna eletrônica", "o que causa as marés", "a Revolução Pernambucana de 1817", "juros compostos", "como nasce um furacão", "o que é inflação", "como o GPS sabe onde estou"], ["um exemplo do dia a dia", "uma analogia", "três tópicos", "uma pergunta no final"]),
 "Escreva {} sobre {}.": (["um cordel curto", "um poema", "uma crônica", "uma carta", "um diálogo engraçado"], ["o carnaval de Olinda", "a chuva no Recife", "um gato preguiçoso", "o último trem", "saudade", "um computador teimoso", "a feira de sábado"]),
 "Solve step by step: {}": (["a train leaves at 9:00 at 80 km/h and another at 10:00 at 110 km/h; when does it catch up?", "how many ways can 5 people sit around a round table?", "what is the sum of the first 200 odd numbers?", "a tank fills in 6 h and drains in 9 h; with both open, how long to fill?", "find x if 3x^2 - 12x + 9 = 0", "what is the probability of two sixes in four dice rolls?", "how many trailing zeros does 100! have?", "a 20% discount then a 10% tax: what is the net change?"],),
 "Plan {} on a budget of {}.": (["a weekend in Rome", "a garden for beginners", "a home office", "a birthday party", "a week of dinners", "a road trip", "a small podcast studio"], ["$100", "$300", "$500", "$1,000"]),
 "Escribe {} sobre {}.": (["un poema corto", "un cuento breve", "una carta de amor", "un diálogo"], ["el mar", "una ciudad sin relojes", "un café a medianoche", "la luna y un pescador"]),
 "Compare {} in a few bullet points.": (["TCP and UDP", "cats and dogs as pets", "SQL and NoSQL", "trains and planes", "Stoicism and Epicureanism", "solar and wind power", "espresso and filter coffee", "Mars and Venus", "chess and Go", "Bach and Mozart"],),
 "Write a SQL query that finds {}, then explain it.": (["the top 5 customers by revenue", "duplicate e-mails", "employees paid above their department average", "days with no sales", "the second highest salary", "a running total per month"],),
 "Donne-moi {} pour {}.": (["cinq conseils", "un plan simple", "une routine"], ["mieux dormir", "apprendre la guitare", "courir dix kilomètres", "parler en public"]),
 "What would happen if {}?": (["the Moon disappeared", "everyone could read minds", "the Internet went down for a week", "Earth spun twice as fast", "humans could photosynthesize", "gold became worthless", "the oceans were fresh water"],),
}


def prompts(n, seed=128):
    import itertools
    r = random.Random(seed); g = {t: [t.format(*c) for c in itertools.product(*v)] for t, v in T.items()}
    for v in g.values(): r.shuffle(v)
    queue = []
    while any(g.values()):  # rotate the templates so that neighbours in the grid differ
        t = [k for k in g if g[k]]; r.shuffle(t); queue += [g[k].pop() for k in t]
    assert len(set(queue)) == len(queue) >= n, len(queue)
    return queue[:n]


if __name__ == "__main__":
    p = prompts(128); print(len(p), *p[:10], sep="\n"); print("total", len(prompts(1)), sum(1 for _ in T))
