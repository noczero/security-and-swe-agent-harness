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
from dataclasses import dataclass, replace

from pii.schema import Span, normalise

# Public census statistics, not personal data: the most common Korean surnames.
SURNAMES = ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임", "한", "오", "서", "신", "권"]
COMPOUND_SURNAMES = ["남궁", "황보", "제갈", "선우"]

# Given-name syllables. NOTE: the research could not find a documented inventory,
# so this is a plausible construction, not an authoritative distribution. That
# limitation belongs in the data card rather than being hidden here.
GIVEN_SYLLABLES = ["철", "수", "영", "희", "지", "은", "민", "하", "서", "준", "도", "윤", "아", "연", "우", "진"]

# Names added to the **training** pool only, never to the held-out ones.
#
# Partitioning the base lists three ways leaves training with roughly 7 surnames
# and 8 given syllables, which is a very small slice of name-space for the type
# that carries the most gold spans. These widen it without touching GEN or TEST,
# so every experiment keeps scoring against the identical evaluation set and the
# comparison stays controlled.
#
# Same caveat as the base list, and it does not go away by being longer: no
# documented inventory of Korean given-name syllables could be found, so this is
# a plausible construction, not an authoritative distribution.
EXTRA_TRAIN_SURNAMES = [
    "황", "안", "송", "류", "전", "홍", "고", "문", "양", "손",
    "배", "백", "허", "유", "남", "심", "노", "곽", "성", "차",
    "주", "구", "원", "천", "방",
]

EXTRA_TRAIN_GIVEN = [
    "예", "시", "소", "채", "나", "다", "라", "미", "애", "재",
    "태", "현", "호", "훈", "규", "승", "인", "종", "찬", "혁",
    "형", "경", "기", "대", "동", "명", "상", "석", "선", "세",
    "용", "자", "창", "해", "혜", "화", "효", "빈", "율", "람",
]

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

# Frames that carry NO cue to the entity's type, shared *verbatim and at matching
# indices* by RRN, PHONE and CARD.
#
# These are the load-bearing part of the scaffold inventory, and they exist
# because of a measurement rather than a hunch. The first trained model scored
# 1.000 on RRN with training frames and 0.244 without them, and inspecting its
# predictions showed 40 of 61 held-out RRNs labelled PHONE. It had learned "the
# number that follows 주민등록번호" instead of the RRN's own shape.
#
# Inside one of these frames there is no cue to read. The only thing that can
# assign the right label is the value's structure, so the gradient has nowhere
# else to go.
AGNOSTIC_KO_ID = [
    "다음 정보를 확인해 주세요: {X}",
    "{X} 맞습니까?",
    "첨부 문서에 {X} 기재되어 있습니다",
    "아래 항목을 검토해 주세요 — {X}",
]

# Sentence scaffolds, partitioned by index so training, tuning and the final test
# never share a frame.
#
# The layout is deliberate:
#
#   0-1   the original two frames, kept so the shipped configuration can be
#         reproduced exactly as an experimental control
#   2-5   widened training frames
#   6-7   GEN — the iteration set
#   8-9   TEST — scored once, at the end
#
# Each held-out pair holds one *cued* frame and one *type-agnostic* frame, so no
# configuration is graded on a distribution skewed towards its own strength.
SCAFFOLDS = {
    "ko_person": [
        "{X}{P} 어제 회의에 참석했습니다",
        "{X}{P} 오늘 휴가를 냈습니다",
        "{X}{P} 보고서를 제출했습니다",
        "담당자 {X}{P} 배정되었습니다",
        "{X}{P} 내일 출장을 갑니다",
        "회의록은 {X}{P} 작성했습니다",
        "{X}{P} 교육을 이수했습니다",
        "추천인은 {X} 입니다",
        "{X}{P} 프로젝트를 맡았습니다",
        "면담 요청자는 {X} 입니다",
    ],
    "ko_rrn": [
        "주민등록번호 {X} 확인 부탁드립니다",
        "신청서에 {X} 적어 주세요",
        "주민번호 {X} 대조를 마쳤습니다",
        AGNOSTIC_KO_ID[0],
        "등록번호는 {X} 입니다",
        AGNOSTIC_KO_ID[1],
        "주민등록번호란에 {X} 기입했습니다",
        AGNOSTIC_KO_ID[2],
        "본인 확인용 주민번호 {X} 제출합니다",
        AGNOSTIC_KO_ID[3],
    ],
    "ko_phone": [
        "연락처 {X}{P} 변경되었습니다",
        "긴급 시 {X}{P} 전화하세요",
        "휴대폰 번호 {X} 저장해 두었습니다",
        AGNOSTIC_KO_ID[0],
        "전화번호 {X} 안내드립니다",
        AGNOSTIC_KO_ID[1],
        "사무실 연락처 {X} 공유합니다",
        AGNOSTIC_KO_ID[2],
        "통화 가능한 번호 {X} 남깁니다",
        AGNOSTIC_KO_ID[3],
    ],
    "ko_card": [
        "결제 카드번호 {X} 등록 완료",
        "환불 카드 {X} 확인했습니다",
        "신용카드 {X} 승인되었습니다",
        AGNOSTIC_KO_ID[0],
        "카드번호 {X} 입력해 주세요",
        AGNOSTIC_KO_ID[1],
        "체크카드 {X} 연결했습니다",
        AGNOSTIC_KO_ID[2],
        "결제 수단 카드 {X} 변경합니다",
        AGNOSTIC_KO_ID[3],
    ],
    "ko_address": [
        "배송지는 {X}{P} 입니다",
        "사무실이 {X}{P} 이전했습니다",
        "등록된 주소는 {X} 입니다",
        "{X}{P} 방문 예정입니다",
        "계약서상 주소 {X} 확인했습니다",
        "택배를 {X}{P} 보냈습니다",
        "거주지가 {X}{P} 변경되었습니다",
        "{X} 부근에서 만납시다",
        "청구지 주소는 {X} 입니다",
        "{X} 일대를 조사했습니다",
    ],
    "ko_org": [
        "{X}{P} 신규 계약을 체결했습니다",
        "{X}{P} 채용 공고를 냈습니다",
        "{X}{P} 신제품을 발표했습니다",
        "협력사는 {X} 입니다",
        "{X}{P} 사무실을 확장했습니다",
        "감사 대상은 {X} 입니다",
        "{X}{P} 실적을 공시했습니다",
        "발주처는 {X} 입니다",
        "{X}{P} 지점을 열었습니다",
        "수신처는 {X} 입니다",
    ],
    "en_person": [
        "Please contact {X} about the report",
        "The reviewer assigned was {X} last week",
        "{X} approved the request yesterday",
        "The meeting was chaired by {X}",
        "Escalate this to {X} if it recurs",
        "Notes were taken by {X}",
        "{X} will present the findings",
        "The account is managed by {X}",
        "{X} signed off on the change",
        "Please copy {X} on the reply",
    ],
    "en_email": [
        "Send the invoice to {X} today",
        "Replies should go to {X} instead",
        "Forward the summary to {X}",
        "The contact address is {X}",
        "Add {X} to the distribution list",
        "Confirmation was sent to {X}",
        "Please write to {X} directly",
        "Registered under {X}",
        "Bounce notices go to {X}",
        "The listed address is {X}",
    ],
    "en_card": [
        "The card number is {X} for reference",
        "Charge it to {X} on file",
        "Payment was taken from {X}",
        "Please verify {X} before processing",
        "The saved card {X} has expired",
        "Check the following: {X}",
        "Refund was issued to {X}",
        "The record shows {X}",
        "Billing uses {X} by default",
        "See the attached detail: {X}",
    ],
    "en_org": [
        "The agreement with {X} was signed",
        "A partnership with {X} was announced",
        "{X} filed its annual report",
        "The supplier is {X}",
        "{X} opened a new office",
        "The audit covered {X}",
        "{X} acquired a competitor",
        "The vendor of record is {X}",
        "{X} published its results",
        "Invoices are issued by {X}",
    ],
    "hard_name": [
        "{X}은 학교에 갔습니다",
        "{X}은 회의를 준비했습니다",
        "{X}은 보고서를 읽었습니다",
        "{X}은 오늘 결근했습니다",
        "{X}은 자료를 정리했습니다",
        "{X}은 회신을 기다립니다",
        "{X}은 교육에 참석했습니다",
        "{X}은 서류를 제출했습니다",
        "{X}은 출장을 다녀왔습니다",
        "{X}은 계약을 검토했습니다",
    ],
    "hard_addr": [
        "{X}로 이사했습니다",
        "{X}로 배송해 주세요",
        "{X}로 서류를 보냈습니다",
        "{X}로 방문하겠습니다",
        "{X}로 주소를 변경했습니다",
        "{X}로 등기를 발송했습니다",
        "{X}로 택배가 도착했습니다",
        "{X}로 안내해 주세요",
        "{X}로 청구서를 보냅니다",
        "{X}로 이전 예정입니다",
    ],
    "switched": [
        "담당 {K}{P} {E} 에게 전달했습니다",
        "확인 요청 {K}{P} {E} 참조 바랍니다",
        "담당자 {K}{P} {E} 와 협의했습니다",
        "보고자 {K}{P} {E} 에게 문의했습니다",
        "작성자 {K}{P} {E} 로 표기되었습니다",
        "책임자 {K}{P} {E} 확인했습니다",
        "발신자 {K}{P} {E} 와 미팅했습니다",
        "전달자 {K}{P} {E} 회신 바랍니다",
        "요청자 {K}{P} {E} 에게 공유했습니다",
        "승인자 {K}{P} {E} 처리했습니다",
    ],
}

# Sentences whose digit strings are **not** PII, partitioned by the same index
# groups as the scaffolds.
#
# The generator previously emitted only positive examples: every sentence it made
# contained an entity. So the model had never once seen a number it was supposed
# to leave alone, and it shows — the first run's Korean PHONE scored recall 1.000
# against precision 0.399, firing on essentially anything digit-shaped.
#
# The order numbers here are deliberately RRN-shaped (`20260803-1147`) and the
# postcodes deliberately look like address fragments, because a negative that
# looks nothing like the positives teaches nothing. Nothing here is card-shaped:
# a 16-digit Luhn-valid negative would teach the model to miss real cards.
# Each entry is (frame, number kind). The numbers are generated rather than
# fixed: with literal strings there would be only a dozen distinct negatives, and
# the model would memorise those exact sentences instead of learning that a digit
# run without a supporting shape is not an identifier.
DISTRACTORS_KO = [
    ("주문번호 {N} 로 접수되었습니다", "order"),
    ("회의는 {N} 입니다", "date_ko"),
    ("총 결제 금액은 {N}원입니다", "money"),
    ("문서 번호 {N} 참조 바랍니다", "docnum"),
    ("재고 수량 {N} 개를 확인했습니다", "count"),
    ("버전 {N} 로 업데이트했습니다", "version"),
    ("접수번호 {N} 확인했습니다", "order"),
    ("우편번호 {N} 입니다", "postcode"),
    ("출석 인원은 {N}명입니다", "count"),
    ("예산은 {N}원으로 잡혔습니다", "money"),
]

DISTRACTORS_EN = [
    ("Order {N} was received today", "order"),
    ("The meeting is on {N}", "date_en"),
    ("The invoice total was {N} KRW", "money"),
    ("Document {N} is attached", "docnum"),
    ("Stock count came to {N} units", "count"),
    ("Version {N} shipped last week", "version"),
    ("Reference {N} was logged", "order"),
    ("The postcode is {N}", "postcode"),
    ("Attendance was {N} people", "count"),
    ("The budget was set at {N}", "money"),
]


# Sentences with no PII and no numbers either — ordinary prose.
#
# The numeric distractors above teach that a digit run is not automatically an
# identifier. They teach nothing about *words*, and the gap showed: the model
# labelled 교육 ("education") as an ORG in 34 held-out sentences, because it had
# never seen an unfamiliar Korean noun sitting where entities usually sit and
# guessed that an unknown word in that position must be one.
#
# **Training only.** Adding these to the evaluation sets would change their
# contents and break comparability with every run already scored, so they are
# never generated for DEV, GEN or TEST.
#
# The vocabulary here is deliberately disjoint from every scaffold: putting the
# evaluation set's own nouns into training would be memorising the development
# set rather than fixing the weakness it revealed.
TEXT_DISTRACTORS_KO = [
    "공지 사항을 게시판에 올렸습니다",
    "예산 심의가 다음 주에 열립니다",
    "안전 점검 절차를 갱신했습니다",
    "재고 정리를 마무리했습니다",
    "품질 기준을 다시 살펴봤습니다",
    "설비 점검이 완료되었습니다",
    "발표 자료를 수정했습니다",
    "규정 개정안을 배포했습니다",
    "일정 변경을 알려 드립니다",
    "업무 인수인계를 진행했습니다",
]

TEXT_DISTRACTORS_EN = [
    "The notice was posted on the board",
    "Budget review opens next week",
    "Safety inspection procedures were updated",
    "Inventory reconciliation is complete",
    "Quality thresholds were revisited",
    "Equipment maintenance has finished",
    "The presentation deck was revised",
    "The amended policy circulated internally",
    "The revised timetable takes effect Monday",
    "The handover process is underway",
]


def distractor_number(kind: str, rng: random.Random) -> str:
    """A number that is emphatically not PII, in a shape that invites confusion.

    `order` is deliberately RRN-shaped — eight digits, a hyphen, four more — and
    `postcode` is deliberately address-adjacent. A negative that looks nothing
    like a positive is free to classify and teaches the model nothing.
    """
    if kind == "order":
        return f"2026{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}-{rng.randrange(10000):04d}"
    if kind == "date_ko":
        return f"2026년 {rng.randint(1, 12)}월 {rng.randint(1, 28)}일 {rng.randint(9, 18)}시"
    if kind == "date_en":
        month = ["January", "February", "March", "April", "May", "June", "July",
                 "August", "September", "October", "November", "December"][rng.randrange(12)]
        return f"{rng.randint(1, 28)} {month} 2026 at {rng.randint(9, 18)}:{rng.randrange(60):02d}"
    if kind == "money":
        return f"{rng.randint(1, 9)},{rng.randrange(1000):03d},{rng.randrange(1000):03d}"
    if kind == "docnum":
        return f"2026-{rng.randrange(10000):04d}"
    if kind == "count":
        return str(rng.randint(2, 9999))
    if kind == "version":
        return f"{rng.randint(1, 9)}.{rng.randrange(100)}.{rng.randrange(1000)}"
    if kind == "postcode":
        return f"{rng.randrange(100000):05d}"
    raise ValueError(f"unknown distractor kind {kind!r}")

# Index groups. TRAIN_SCAFFOLDS is what a widened run trains on; SHIPPED_SCAFFOLDS
# reproduces the two-frame configuration the first reported model was trained on,
# so the two can be compared on identical held-out frames.
SHIPPED_SCAFFOLDS = (0, 1)
TRAIN_SCAFFOLDS = (0, 1, 2, 3, 4, 5)
GEN_SCAFFOLDS = (6, 7)
TEST_SCAFFOLDS = (8, 9)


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
    def split(seed: int = 0, widen_train: bool = False) -> tuple["Pools", "Pools", "Pools"]:
        """Partition every pool three ways: train, GEN and TEST.

        Three rather than two because GEN is used to *choose between*
        configurations, which makes it a development set the moment it is read.
        TEST exists so there is still a number nothing was tuned against.
        """
        rng = random.Random(seed)

        def thirds(items: list[str]) -> tuple[list[str], list[str], list[str]]:
            shuffled = sorted(items)
            rng.shuffle(shuffled)
            # Training gets the largest share; the two held-out sets only have to
            # be big enough to combine into distinct entities.
            cut_a = max(1, len(shuffled) // 2)
            cut_b = cut_a + max(1, (len(shuffled) - cut_a) // 2)
            return shuffled[:cut_a], shuffled[cut_a:cut_b], shuffled[cut_b:]

        parts = [
            thirds(x)
            for x in (SURNAMES, GIVEN_SYLLABLES, EN_FIRST, EN_LAST, PROVINCES, ROADS, ORG_BASES, EN_ORGS)
        ]
        pools = [Pools(*[p[i] for p in parts]) for i in range(3)]

        if widen_train:
            # Appended to training only. The held-out pools are untouched, so the
            # evaluation sets stay byte-identical across experiments.
            pools[0] = replace(
                pools[0],
                surnames=pools[0].surnames + EXTRA_TRAIN_SURNAMES,
                given=pools[0].given + EXTRA_TRAIN_GIVEN,
            )
        return tuple(pools)


@dataclass
class Example:
    text: str
    spans: list[Span]
    bucket: str


class Synthesiser:
    """Generates labelled examples from a pool half."""

    def __init__(self, pools: Pools, seed: int = 0, scaffold_indices=TRAIN_SCAFFOLDS):
        """`scaffold_indices` selects which sentence frames this instance may use.

        Passing a narrow set is how the shipped two-frame configuration is
        reproduced as an experimental control.
        """
        self.pools = pools
        self.rng = random.Random(seed)
        self.scaffold_indices = tuple(scaffold_indices)

    def _scaffold(self, key: str) -> str:
        options = SCAFFOLDS[key]
        allowed = [options[i] for i in self.scaffold_indices if i < len(options)]
        return self.rng.choice(allowed)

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

    def distractor(self) -> Example:
        """A sentence with numbers in it and no PII at all.

        Returns zero spans on purpose. Every prediction made here is a false
        positive, which is the only way precision can be measured honestly —
        an evaluation set in which every sentence contains an entity cannot
        penalise a model for over-firing.
        """
        korean = self.rng.random() < 0.6
        pool = DISTRACTORS_KO if korean else DISTRACTORS_EN
        allowed = [pool[i] for i in self.scaffold_indices if i < len(pool)]
        frame, kind = self.rng.choice(allowed)
        text = frame.replace("{N}", distractor_number(kind, self.rng))
        return Example(text=normalise(text), spans=[], bucket="ko" if korean else "en")

    def distractors(self, n: int) -> list[Example]:
        return [self.distractor() for _ in range(n)]

    def text_distractor(self) -> Example:
        """Ordinary prose: no PII, no numbers. Training only — see the note above."""
        korean = self.rng.random() < 0.6
        pool = TEXT_DISTRACTORS_KO if korean else TEXT_DISTRACTORS_EN
        allowed = [pool[i] for i in self.scaffold_indices if i < len(pool)]
        return Example(text=normalise(self.rng.choice(allowed)), spans=[], bucket="ko" if korean else "en")

    def text_distractors(self, n: int) -> list[Example]:
        return [self.text_distractor() for _ in range(n)]

    # --- driver ------------------------------------------------------------

    def generate(self, n: int) -> list[Example]:
        makers = [
            self.korean_person, self.korean_rrn, self.korean_phone, self.korean_address,
            self.korean_org, self.korean_card, self.english_person, self.english_email,
            self.english_card, self.english_org, self.code_switched,
            self.hard_negative, self.hard_negative,  # weighted: boundaries are the hard part
        ]
        return [self.rng.choice(makers)() for _ in range(n)]
