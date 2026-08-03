"""Synthetic PII generation for English, Korean and code-switched text.

Every example this produces must satisfy the round-trip invariant: slicing a
gold span returns the entity exactly, and pre-split -> tag -> decode returns the
same spans. That check runs in the tests over a large sample, which makes a
mislabelled example a generation-time failure rather than something later
blamed on the model.

Two rules here are corrections to obvious-but-wrong approaches, both from the
Korean-formats research:

- **Particles are attached in the text but excluded from the span**, and never
  stripped programmatically. Stripping corrupts correct spans, because `은` is a
  common name-final syllable and `도` a province suffix. The generator therefore
  emits *hard negatives* so the boundary is learnable.
- **RRNs come in two populations.** Pre-2020 numbers satisfy the check digit;
  the October 2020 reform randomised the trailing digits, so post-2020 numbers
  mostly do not. Emitting only the valid ones would teach a distribution that
  does not exist and invite a checksum-gated detector that misses most real ones.

Nothing here is fetched from the web. Formats come from specifications; every
value is constructed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from pii.schema import Span, normalise

# Public census statistics, not personal data: the most common Korean surnames.
SURNAMES = ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임", "한", "오", "서", "신", "권"]
COMPOUND_SURNAMES = ["남궁", "황보", "제갈", "선우"]

# Given-name syllables. NOTE: the research could not find a documented inventory,
# so this is a plausible construction, not an authoritative distribution. That
# limitation belongs in the data card rather than being hidden here.
GIVEN_SYLLABLES = ["철", "수", "영", "희", "지", "은", "민", "하", "서", "준", "도", "윤", "아", "연", "우", "진"]

EN_FIRST = ["John", "Mary", "David", "Anna", "Peter", "Sarah", "Michael", "Laura"]
EN_LAST = ["Smith", "Jones", "Brown", "Wilson", "Taylor", "Clark", "Lewis", "Walker"]

PROVINCES = ["서울특별시", "부산광역시", "대구광역시", "인천광역시", "강원도", "경기도", "충청북도", "전라남도"]
DISTRICTS = ["강남구", "종로구", "해운대구", "수성구", "일산동구", "분당구", "청주시", "여수시"]
ROADS = ["세종대로", "테헤란로", "중앙로", "번영로", "한밭대로", "동백로", "산업로", "학원길"]
DONGS = ["역삼동", "삼성동", "우동", "범어동", "정자동", "봉명동", "학동", "중앙동"]

ORG_BASES = ["한국전자", "대한물산", "서울제약", "동양건설", "미래통신", "새한금융"]
ORG_SUFFIXES = ["주식회사", "(주)", "그룹", "대학교", "병원", "은행"]
EN_ORGS = ["Acme Corp", "Globex Ltd", "Initech", "Umbrella Group", "Stark Industries"]

EMAIL_DOMAINS = ["example.com", "example.org", "test.co.kr", "mail.example.net"]

# Honorifics and titles that attach to a name but sit OUTSIDE the span.
HONORIFICS = ["님", "씨", "군", "양", "선생님", "교수님"]

# Issuer prefixes by documented card-scheme ranges; numbers are Luhn-completed.
CARD_PREFIXES = ["4", "51", "52", "53", "54", "55", "37", "9430"]

# Sentence scaffolds, partitioned like the entity pools. The GEN evaluation set
# uses the held-out half, so a high GEN score cannot come from having memorised
# the frame a sentence is built on - only from having learned the entity.
SCAFFOLDS = {
    "ko_person":  ["{X}{P} 어제 회의에 참석했습니다",     "{X}{P} 오늘 휴가를 냈습니다"],
    "ko_rrn":     ["주민등록번호 {X} 확인 부탁드립니다",   "신청서에 {X} 적어 주세요"],
    "ko_phone":   ["연락처 {X}{P} 변경되었습니다",        "긴급 시 {X}{P} 전화하세요"],
    "ko_address": ["배송지는 {X}{P} 입니다",              "사무실이 {X}{P} 이전했습니다"],
    "ko_org":     ["{X}{P} 신규 계약을 체결했습니다",      "{X}{P} 채용 공고를 냈습니다"],
    "ko_card":    ["결제 카드번호 {X} 등록 완료",          "환불 카드 {X} 확인했습니다"],
    "en_person":  ["Please contact {X} about the report", "The reviewer assigned was {X} last week"],
    "en_email":   ["Send the invoice to {X} today",        "Replies should go to {X} instead"],
    "en_card":    ["The card number is {X} for reference", "Charge it to {X} on file"],
    "en_org":     ["The agreement with {X} was signed",    "A partnership with {X} was announced"],
    "hard_name":  ["{X}은 학교에 갔습니다",                "{X}은 회의를 준비했습니다"],
    "hard_addr":  ["{X}로 이사했습니다",                  "{X}로 배송해 주세요"],
    "switched":   ["담당 {K}{P} {E} 에게 전달했습니다",    "확인 요청 {K}{P} {E} 참조 바랍니다"],
}


def has_batchim(syllable: str) -> bool:
    """True when a Hangul syllable ends in a final consonant.

    Korean particle allomorphs are selected by this, so getting it wrong
    produces text no Korean speaker would write.
    """
    if not syllable or not ("가" <= syllable[-1] <= "힣"):
        return False
    return (ord(syllable[-1]) - 0xAC00) % 28 != 0


def particle(word: str, kind: str) -> str:
    """Pick the right allomorph for the word's final syllable."""
    pairs = {
        "topic": ("은", "는"),
        "subject": ("이", "가"),
        "object": ("을", "를"),
        "with": ("과", "와"),
        "to": ("으로", "로"),
    }
    with_batchim, without = pairs[kind]
    return with_batchim if has_batchim(word) else without


def luhn_complete(prefix: str, rng: random.Random, length: int = 16) -> str:
    """Extend a prefix to a Luhn-valid number of the requested length."""
    body = prefix + "".join(str(rng.randrange(10)) for _ in range(length - len(prefix) - 1))
    total = 0
    for index, digit in enumerate(reversed(body)):
        value = int(digit)
        if index % 2 == 0:  # position of the check digit is odd from the right
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return body + str((10 - total % 10) % 10)


def rrn(rng: random.Random, *, post_2020: bool | None = None) -> str:
    """A synthetic resident registration number.

    Pre-2020: weights [2..9, 2..5] over digits 1-12, mod 11, then (11 - r) mod 10.
    Post-2020: the trailing six digits are arbitrary, so the checksum usually
    fails. Both populations exist in the wild and both must be generated.
    """
    if post_2020 is None:
        post_2020 = rng.random() < 0.5
    birth = f"{rng.randrange(100):02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}"
    sex = str(rng.choice([1, 2, 3, 4]))
    tail = f"{rng.randrange(100000):05d}"
    if post_2020:
        return f"{birth}-{sex}{tail}{rng.randrange(10)}"
    body = birth + sex + tail
    weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    check = (11 - sum(int(d) * w for d, w in zip(body, weights)) % 11) % 10
    return f"{birth}-{sex}{tail}{check}"


def korean_phone(rng: random.Random) -> str:
    """Mobile, landline or international, respecting the numbering rule.

    Mobile is `010-ABYY-YYYY` with A in 2-9; the brief's own `010-1234-5678` is a
    placeholder that violates this, so it must not be the generated pattern.
    """
    style = rng.randrange(4)
    middle = f"{rng.randint(2, 9)}{rng.randrange(1000):03d}"
    last = f"{rng.randrange(10000):04d}"
    if style == 0:
        return f"010-{middle}-{last}"
    if style == 1:
        return f"010{middle}{last}"
    if style == 2:
        area = rng.choice(["02", "031", "032", "051", "053", "062", "064"])
        return f"{area}-{rng.randrange(1000):03d}-{last}"
    return f"+82-10-{middle}-{last}"


@dataclass(frozen=True)
class Pools:
    """Entity pools, partitioned before generation.

    The partition is what makes the GEN evaluation set meaningful: no entity
    string may appear in both halves, so a high GEN score cannot come from
    having memorised the pool.
    """

    surnames: list[str]
    given: list[str]
    en_first: list[str]
    en_last: list[str]
    provinces: list[str]
    roads: list[str]
    org_bases: list[str]
    en_orgs: list[str]

    @staticmethod
    def split(seed: int = 0) -> tuple["Pools", "Pools"]:
        rng = random.Random(seed)

        def halve(items: list[str]) -> tuple[list[str], list[str]]:
            shuffled = sorted(items)
            rng.shuffle(shuffled)
            middle = max(1, len(shuffled) // 2)
            return shuffled[:middle], shuffled[middle:]

        parts = [
            halve(x)
            for x in (SURNAMES, GIVEN_SYLLABLES, EN_FIRST, EN_LAST, PROVINCES, ROADS, ORG_BASES, EN_ORGS)
        ]
        return (Pools(*[p[0] for p in parts]), Pools(*[p[1] for p in parts]))


@dataclass
class Example:
    text: str
    spans: list[Span]
    bucket: str


class Synthesiser:
    """Generates labelled examples from a pool half."""

    def __init__(self, pools: Pools, seed: int = 0, scaffold_half: int = 0):
        """`scaffold_half` 0 is the training frames, 1 the held-out ones."""
        self.pools = pools
        self.rng = random.Random(seed)
        self.scaffold_half = scaffold_half

    def _scaffold(self, key: str) -> str:
        options = SCAFFOLDS[key]
        return options[self.scaffold_half % len(options)]

    # --- entity surfaces ---------------------------------------------------

    def korean_name(self) -> str:
        rng = self.rng
        if rng.random() < 0.08:
            return f"{rng.choice(COMPOUND_SURNAMES)} {''.join(rng.choices(self.pools.given, k=2))}"
        return rng.choice(self.pools.surnames) + "".join(rng.choices(self.pools.given, k=2))

    def english_name(self) -> str:
        return f"{self.rng.choice(self.pools.en_first)} {self.rng.choice(self.pools.en_last)}"

    def email(self) -> str:
        user = self.rng.choice(self.pools.en_first).lower()
        return f"{user}{self.rng.randrange(100)}@{self.rng.choice(EMAIL_DOMAINS)}"

    def address(self) -> str:
        rng = self.rng
        province = rng.choice(self.pools.provinces)
        district = rng.choice(DISTRICTS)
        if rng.random() < 0.5:  # 도로명
            return f"{province} {district} {rng.choice(self.pools.roads)} {rng.randint(1, 300)}"
        return f"{province} {district} {rng.choice(DONGS)} {rng.randint(1, 900)}-{rng.randint(1, 99)}"

    def organisation(self) -> str:
        rng = self.rng
        if rng.random() < 0.3:
            return rng.choice(self.pools.en_orgs)
        space = " " if rng.random() < 0.6 else ""
        return f"{rng.choice(self.pools.org_bases)}{space}{rng.choice(ORG_SUFFIXES)}"

    # --- assembly ----------------------------------------------------------

    def _place(self, template: str, slot: str, value: str, label: str, bucket: str) -> Example:
        """Substitute one entity into a template and record its exact span."""
        index = template.index(slot)
        text = normalise(template.replace(slot, value, 1))
        return Example(text=text, spans=[Span(index, index + len(value), label)], bucket=bucket)

    def korean_person(self) -> Example:
        name = self.korean_name()
        rng = self.rng
        style = rng.randrange(3)
        if style == 0:
            suffix = particle(name, rng.choice(["topic", "subject"]))
        elif style == 1:
            suffix = rng.choice(HONORIFICS)
        else:
            suffix = ""
        template = self._scaffold("ko_person").replace("{P}", suffix)
        return self._place(template, "{X}", name, "PER", "ko")

    def korean_rrn(self) -> Example:
        return self._place(self._scaffold("ko_rrn"), "{X}", rrn(self.rng), "RRN", "ko")

    def korean_phone(self) -> Example:
        value = korean_phone(self.rng)
        tail = particle(value, "to") if self.rng.random() < 0.5 else ""
        return self._place(self._scaffold("ko_phone").replace("{P}", tail), "{X}", value, "PHONE", "ko")

    def korean_address(self) -> Example:
        value = self.address()
        tail = self.rng.choice(["에서", "로", "에", ""])
        return self._place(self._scaffold("ko_address").replace("{P}", tail), "{X}", value, "ADDRESS", "ko")

    def korean_org(self) -> Example:
        value = self.organisation()
        tail = particle(value, "topic") if self.rng.random() < 0.5 else ""
        return self._place(self._scaffold("ko_org").replace("{P}", tail), "{X}", value, "ORG", "ko")

    def korean_card(self) -> Example:
        value = luhn_complete(self.rng.choice(CARD_PREFIXES), self.rng)
        if self.rng.random() < 0.5:
            value = "-".join(value[i : i + 4] for i in range(0, 16, 4))
        return self._place(self._scaffold("ko_card"), "{X}", value, "CARD", "ko")

    def english_person(self) -> Example:
        return self._place(self._scaffold("en_person"), "{X}", self.english_name(), "PER", "en")

    def english_email(self) -> Example:
        return self._place(self._scaffold("en_email"), "{X}", self.email(), "EMAIL", "en")

    def english_card(self) -> Example:
        value = luhn_complete(self.rng.choice(CARD_PREFIXES), self.rng)
        return self._place(self._scaffold("en_card"), "{X}", value, "CARD", "en")

    def english_org(self) -> Example:
        return self._place(self._scaffold("en_org"), "{X}", self.rng.choice(self.pools.en_orgs), "ORG", "en")

    def code_switched(self) -> Example:
        """Both languages, both entity types, in one sentence."""
        rng = self.rng
        korean = self.korean_name()
        english = self.english_name() if rng.random() < 0.5 else self.email()
        label = "EMAIL" if "@" in english else "PER"
        frame = self._scaffold("switched")
        text = normalise(
            frame.replace("{K}", korean)
            .replace("{P}", particle(korean, "subject"))
            .replace("{E}", english)
        )
        start_ko = text.index(korean)
        start_en = text.index(english, start_ko + len(korean))
        return Example(
            text=text,
            spans=[
                Span(start_ko, start_ko + len(korean), "PER"),
                Span(start_en, start_en + len(english), label),
            ],
            bucket="code_switched",
        )

    # --- hard negatives ----------------------------------------------------

    def hard_negative(self) -> Example:
        """The same syllable entity-internal in one place and a particle in another.

        This is what replaces particle-stripping. `지은` is a name whose final
        syllable is also the topic particle; `강원도` is an address whose final
        syllable is also the directional particle. A model that learned "trim
        trailing 은/도" would be wrong on both.
        """
        rng = self.rng
        if rng.random() < 0.5:
            name = rng.choice(self.pools.surnames) + "지은"
            template = self._scaffold("hard_name")
            return self._place(template, "{X}", name, "PER", "ko")
        province = "강원도" if rng.random() < 0.5 else "경기도"
        district = rng.choice(DISTRICTS)
        value = f"{province} {district} {rng.choice(self.pools.roads)} {rng.randint(1, 200)}"
        return self._place(self._scaffold("hard_addr"), "{X}", value, "ADDRESS", "ko")

    # --- driver ------------------------------------------------------------

    def generate(self, n: int) -> list[Example]:
        makers = [
            self.korean_person, self.korean_rrn, self.korean_phone, self.korean_address,
            self.korean_org, self.korean_card, self.english_person, self.english_email,
            self.english_card, self.english_org, self.code_switched,
            self.hard_negative, self.hard_negative,  # weighted: boundaries are the hard part
        ]
        return [self.rng.choice(makers)() for _ in range(n)]
