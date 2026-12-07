import argparse
import json
import random
import string
import time

import pandas as pd
from kafka import KafkaProducer


def rnd(k: int) -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=k))


def make_drift_url() -> str:
    """URL с «новой» структурой: длинные поддомены, редкие TLD, много цифр."""
    subs = ".".join(rnd(random.randint(8, 14)) for _ in range(random.randint(2, 4)))
    tld = random.choice(["xyz", "top", "tk", "click"])
    path = "/" + "-".join(rnd(8) for _ in range(3))
    query = "?id=" + "".join(random.choices(string.digits, k=random.randint(10, 20)))
    return f"http://{subs}.{rnd(10)}.{tld}{path}{query}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["normal", "drift"], default="normal")
    p.add_argument("--n", type=int, default=300, help="сколько URL отправить")
    p.add_argument("--delay", type=float, default=0.3, help="пауза между сообщениями, сек")
    p.add_argument("--bootstrap", default="localhost:9094")
    p.add_argument("--topic", default="urls")
    args = p.parse_args()

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    if args.mode == "normal":
        urls = pd.read_csv("data/processed/urls.csv")["url"].sample(args.n).tolist()
    else:
        urls = [make_drift_url() for _ in range(args.n)]

    for i, url in enumerate(urls, 1):
        producer.send(args.topic, {"url": url})
        if i % 20 == 0:
            print(f"отправлено {i}/{args.n} ({args.mode})")
        time.sleep(args.delay)

    producer.flush()
    print("готово")


if __name__ == "__main__":
    main()
