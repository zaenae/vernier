"""Synthetic messy orders, invoices and similar notes with known answers."""
import datetime
import random

FIRST = ["Maya", "Tom", "Ines", "Rahul", "Greta", "Omar", "Lucy", "Pavel", "Aisha", "Ben", "Noor", "Kofi", "Elena", "Sam", "Yuki", "Carla", "Dev", "Hanna"]
LAST = ["Patel", "Novak", "Okafor", "Lind", "Moreau", "Haddad", "Reyes", "Kim", "Walsh", "Bauer", "Costa", "Singh", "Ito", "Farrow", "Dunn", "Berg"]
FIRMS = ["Harbor Supply", "Pine & Co", "Northgate Tools", "Bluebird Foods", "Kestrel Print", "Atlas Parts",
         "Old Mill Bakery", "Quarry Lane Ltd", "Sunrise Textiles", "Delta Office"]
GOODS = ["blue folders", "A4 paper", "steel bolts M6", "oak shelves", "desk lamps", "green tea 200g",
         "printer toner", "cotton towels", "USB cables", "glass jars", "paint rollers", "hand soap",
         "packing tape", "LED bulbs", "rubber gloves", "notebooks"]
CITIES = ["Leeds", "Porto", "Denver", "Pune", "Malmo", "Bristol", "Lyon", "Austin", "Cork", "Turin"]


def obj(props, need=None):
    return {"type": "object", "properties": props, "required": need or list(props), "additionalProperties": False}


TEXT = {"type": "string"}
INT = {"type": "integer"}
NUM = {"type": "number"}
BOOL = {"type": "boolean"}
DATE = {"type": "string", "format": "date"}


def maybe(t):
    return {**t, "type": [t["type"], "null"]}


def enum(*v):
    return {"enum": list(v)}


SCHEMAS = {
    "order": obj({"customer": TEXT, "items": {"type": "array", "items": obj({"product": TEXT, "quantity": INT})},
                  "deliver_by": DATE, "city": TEXT, "urgent": BOOL}),
    "invoice": obj({"seller": TEXT, "invoice_number": TEXT, "issued": DATE,
                    "lines": {"type": "array", "items": obj({"description": TEXT, "quantity": INT, "unit_price": NUM})},
                    "total": NUM, "currency": enum("USD", "EUR", "GBP", "INR")}),
    "shipment": obj({"tracking_code": TEXT, "carrier": TEXT, "status": enum("sent", "delayed", "delivered", "lost"),
                     "weight_kg": NUM, "expected": DATE, "parcels": INT}),
    "booking": obj({"guest": TEXT, "nights": INT, "check_in": DATE, "room": enum("single", "double", "suite"),
                    "breakfast": BOOL, "phone": maybe(TEXT)}),
    "refund": obj({"customer": TEXT, "order_number": TEXT, "product": TEXT, "amount": NUM,
                   "reason": enum("damaged", "late", "wrong item", "changed mind")}),
    "repair": obj({"device": TEXT, "owner": TEXT, "received": DATE, "quote": maybe(NUM), "approved": BOOL}),
    # these two are only used in the test split
    "expense": obj({"employee": TEXT, "trip_city": TEXT, "claims": {"type": "array", "items": obj(
        {"type": enum("taxi", "hotel", "meal", "train"), "amount": NUM})}, "paid_on": DATE}),
    "stock": obj({"warehouse": TEXT, "product": TEXT, "on_hand": INT, "reorder_at": INT,
                  "supplier": maybe(TEXT), "checked": DATE}),
}
HELD_OUT = ("expense", "stock")


class Writer:
    def __init__(self, rng):
        self.rng = rng

    def name(self):
        return f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"

    def day(self):
        d = datetime.date(2025, 1, 1) + datetime.timedelta(self.rng.randrange(700))
        text = self.rng.choice([d.isoformat(), f"{d.day} {d:%B} {d.year}", f"{d:%b} {d.day}, {d.year}",
                                f"{d.day}-{d:%b}-{d.year}"])
        return d.isoformat(), text

    def price(self, top=400):
        x = round(self.rng.uniform(2, top), 2)
        return x, self.rng.choice([f"{x:.2f}", f"{x:,.2f}"])

    def code(self, head):
        return f"{head}-{self.rng.randrange(1000, 99999)}"

    def goods(self, n):
        return self.rng.sample(GOODS, n)

    def noise(self, lines):
        """Unrelated lines, joined lines, odd spacing and a few typos in ordinary words."""
        r = self.rng
        other, code, (_, day) = self.name(), self.code("REF"), self.day()
        extra = ["sent from my phone", f"cc: {other}", f"old ref {code}, please ignore", "thanks!!",
                 f"last updated {day}", "call me if anything is unclear", f"tel desk {r.randrange(200, 999)}",
                 "-----", "NOTE: prices as agreed"]
        lines = list(lines)
        for x in r.sample(extra, r.randrange(1, 4)):
            lines.insert(r.randrange(len(lines) + 1), x)
        out = lines[0]
        for x in lines[1:]:
            out += r.choice(["\n", "\n", "\n\n", "  ", " / "]) + x
        for word, wrong in [("please", "pls"), ("the", "teh"), ("quantity", "qty"), ("received", "recieved"),
                            ("and", "&"), ("total", "TOTAL")]:
            if r.random() < 0.3:
                out = out.replace(f" {word} ", f" {wrong} ")
        return out


def order(w):
    r = w.rng
    n = r.randrange(1, 4)
    who, city, urgent, (date, day) = w.name(), r.choice(CITIES), r.random() < 0.5, w.day()
    items = [{"product": p, "quantity": r.randrange(2, 90)} for p in w.goods(n)]
    old = r.randrange(2, 90)
    lines = [f"hi, {who} here" if r.random() < 0.5 else f"Customer: {who}"]
    for it in items:
        lines.append(r.choice(["{quantity} x {product}", "{product} - {quantity} pcs", "need {quantity} {product}"])
                     .format(**it))
    if r.random() < 0.4:
        it = items[0]
        lines.append(f"correction: make the {it['product']} {old}, not {it['quantity']}")
        it["quantity"] = old
    lines.append(f"deliver to {city} by {day}")
    lines.append(r.choice(["this is urgent", "we need it fast, top priority"]) if urgent
                 else r.choice(["no rush", "not urgent at all"]))
    return {"customer": who, "items": items, "deliver_by": date, "city": city, "urgent": urgent}, lines


def invoice(w):
    r = w.rng
    firm, no, (date, day) = r.choice(FIRMS), w.code("INV"), w.day()
    cur, sign = r.choice([("USD", "$"), ("EUR", "€"), ("GBP", "£"), ("INR", "Rs ")])
    rows = [{"description": p, "quantity": r.randrange(1, 30), "unit_price": w.price(90)[0]}
            for p in w.goods(r.randrange(1, 4))]
    total = round(sum(x["quantity"] * x["unit_price"] for x in rows), 2)
    lines = [r.choice([f"INVOICE {no}", f"Invoice no. {no}"]), f"from {firm}", f"date {day}", f"bill to {w.name()}"]
    lines += [r.choice(["{description}  {quantity} @ {s}{unit_price:.2f}", "{quantity} {description}, {s}{unit_price:.2f} each"])
              .format(s=sign, **x) for x in rows]
    lines.append(f"total due {sign}{total:,.2f}")
    return {"seller": firm, "invoice_number": no, "issued": date, "lines": rows, "total": total,
            "currency": cur}, lines


def shipment(w):
    r = w.rng
    code, who, (date, day) = w.code("TRK"), r.choice(["DHL", "UPS", "FedEx", "Royal Mail"]), w.day()
    status = r.choice(["sent", "delayed", "delivered", "lost"])
    phrase = {"sent": "left our depot this morning", "delayed": "is running late", "delivered": "was handed over, signed for",
              "lost": "cannot be found by anyone"}[status]
    kg, n = round(r.uniform(0.3, 60), 1), r.randrange(1, 9)
    lines = [f"parcel update for {code}", f"{who} says it {phrase}", f"{n} boxes, {kg} kg together",
             r.choice([f"expected on {day}", f"ETA {day}"])]
    return {"tracking_code": code, "carrier": who, "status": status, "weight_kg": kg, "expected": date,
            "parcels": n}, lines


def booking(w):
    r = w.rng
    who, n, (date, day), room = w.name(), r.randrange(1, 12), w.day(), r.choice(["single", "double", "suite"])
    meal, phone = r.random() < 0.5, f"07{r.randrange(10**8, 10**9)}" if r.random() < 0.6 else None
    lines = [f"booking for {who}", f"arriving {day}, staying {n} night{'s' * (n > 1)}", f"{room} room please",
             "with breakfast" if meal else "no breakfast needed"]
    if phone:
        lines.append(f"mobile {phone}")
    return {"guest": who, "nights": n, "check_in": date, "room": room, "breakfast": meal, "phone": phone}, lines


def refund(w):
    r = w.rng
    who, no, item, (x, money) = w.name(), w.code("ORD"), w.goods(1)[0], w.price()
    why, phrase = r.choice([("damaged", "arrived broken"), ("late", "came two weeks after the promised day"),
                            ("wrong item", "is not what I ordered"), ("changed mind", "is fine, I just don't want it any more")])
    lines = [f"order {no}", f"the {item} {phrase}", f"please send back the {money} I paid", f"regards, {who}"]
    return {"customer": who, "order_number": no, "product": item, "amount": x, "reason": why}, lines


def repair(w):
    r = w.rng
    thing = r.choice(["Dell laptop", "Canon printer", "Bosch drill", "iPad Air", "Dyson fan", "Epson scanner"])
    who, (date, day), (x, money) = w.name(), w.day(), w.price()
    known, ok = r.random() < 0.7, r.random() < 0.5
    ok = ok and known
    lines = [f"{thing} for {who}", f"received on {day}", f"quote is {money}" if known else "no quote yet",
             "customer said go ahead" if ok else "customer has not agreed yet"]
    return {"device": thing, "owner": who, "received": date, "quote": x if known else None, "approved": ok}, lines


def expense(w):
    r = w.rng
    who, city, (date, day) = w.name(), r.choice(CITIES), w.day()
    words = {"taxi": "cab from the airport", "hotel": "hotel", "meal": "dinner with client", "train": "train ticket"}
    claims, lines = [], [f"expenses {who}, trip to {city}"]
    for k in r.sample(list(words), r.randrange(1, 4)):
        x, money = w.price(300)
        claims.append({"type": k, "amount": x})
        lines.append(f"{words[k]} {money}")
    lines.append(f"paid out {day}")
    return {"employee": who, "trip_city": city, "claims": claims, "paid_on": date}, lines


def stock(w):
    r = w.rng
    city, item, have, low, (date, day) = r.choice(CITIES), w.goods(1)[0], r.randrange(0, 900), r.randrange(10, 200), w.day()
    firm = r.choice(FIRMS) if r.random() < 0.6 else None
    lines = [f"stock check {city} warehouse", f"{item}: {have} left", f"order more when we hit {low}", f"counted {day}"]
    if firm:
        lines.append(f"we buy these from {firm}")
    return {"warehouse": city, "product": item, "on_hand": have, "reorder_at": low, "supplier": firm,
            "checked": date}, lines


MAKERS = {"order": order, "invoice": invoice, "shipment": shipment, "booking": booking, "refund": refund,
          "repair": repair, "expense": expense, "stock": stock}


def make(kind, seed):
    w = Writer(random.Random(f"{kind}-{seed}"))
    gold, lines = MAKERS[kind](w)
    return {"text": w.noise(lines), "question": f"Read the {kind} note and fill in every field.",
            "schema": SCHEMAS[kind], "gold": gold}
