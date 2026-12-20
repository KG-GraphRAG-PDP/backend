"""Text-to-SPARQL prompts for the UU PDP knowledge graph in GraphDB.

Written against the live repository (Dec 2026): IRI patterns, predicates and the few-shot
queries below were checked against the data. ``tests/integration`` runs every few-shot query
against GraphDB to keep them honest.
"""

from __future__ import annotations

import re

from langchain_core.prompts import ChatPromptTemplate

LAW_IRI = "https://example.org/uu/data/2022/27"

PREFIX_MAP: dict[str, str] = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "eli": "http://data.europa.eu/eli/ontology#",
    "uu": "https://example.org/uu/ontology#",
}

PREFIXES = "\n".join(f"PREFIX {p}: <{iri}>" for p, iri in PREFIX_MAP.items())

_DECLARED_RE = re.compile(r"\bPREFIX\s+([A-Za-z][\w-]*)?\s*:", re.IGNORECASE)


def add_missing_prefixes(query: str) -> str:
    """Prepend PREFIX lines for known prefixes the query uses but does not declare."""
    declared = {m.group(1) or "" for m in _DECLARED_RE.finditer(query)}
    missing = [
        f"PREFIX {p}: <{iri}>"
        for p, iri in PREFIX_MAP.items()
        if p not in declared and re.search(rf"(?<![\w<:/#.-]){re.escape(p)}:", query)
    ]
    return "\n".join([*missing, query]) if missing else query


MODELLING_NOTES = f"""\
Data IRIs (use them directly; the local parts contain "/", so write full <...> IRIs):
- The law:            <{LAW_IRI}>  (a uu:UndangUndang)
- Bab:                <{LAW_IRI}/bab/VI>                  (Roman numeral)
- Bagian:             <{LAW_IRI}/bab/VI/bagian/Ketiga>    (Kesatu, Kedua, Ketiga, ...)
- Pasal:              <{LAW_IRI}/pasal/51>
- Ayat:               <{LAW_IRI}/pasal/51/ayat/1>
- Huruf:              <{LAW_IRI}/pasal/20/ayat/2/huruf/a>   (also .../pasal/N/huruf/x)
- Angka (Pasal 1):    <{LAW_IRI}/pasal/1/angka/4>
- Penjelasan:         <{LAW_IRI}/penjelasan/pasal/10/ayat/1>, general: <{LAW_IRI}/penjelasan/umum>
- Norm:               <{LAW_IRI}/norma/pasal/51/ayat/1/kewajiban>  (…/hak, …/larangan, …/kebolehan,
                      …/kewenangan)
- Sanction:           <{LAW_IRI}/sanksi/pasal/67/ayat/3>
- Defined term:       <{LAW_IRI}/konsep/data-pribadi>
- Data category:      <{LAW_IRI}/kategori/data-biometrik>
- Preamble:           <{LAW_IRI}/menimbang/a> (uu:Konsideran), <{LAW_IRI}/mengingat> (uu:DasarHukum)

Structure:
- uu:has_part / uu:is_part_of link ONLY a direct parent and child. They are NOT transitive:
  use the property path uu:is_part_of* (or +) to reach a Pasal's ayat, huruf, etc.
  Law -> Bab -> (Bagian ->) Pasal -> Ayat -> Huruf; Pasal 1 -> Angka.
- Every subdivision has rdfs:label ("Pasal 51", "ayat (1)", "huruf d", "angka 6", "BAB VI",
  "Bagian Ketiga"), uu:nomor (a plain string: "51", "1", "d", "VI", "Ketiga") and uu:urutan
  (integer position inside its parent; NOT the article number).
- uu:teks (@id) holds the statutory text on Pasal (when it has no ayat), Ayat, Huruf, Angka,
  Konsideran and Penjelasan nodes. A Pasal that has ayat usually has no uu:teks itself.
- Bab and Bagian titles are in eli:title (@id, Bab titles are UPPER CASE).
- Penjelasan nodes: ?penjelasan uu:menjelaskan ?provision ; uu:teks ?text. The inverse is
  ?provision uu:penjelasan ?penjelasan. uu:cukupJelas true means the text is just "Cukup jelas."

Norms (no text of their own; join to the provision that states them):
- Classes uu:Hak, uu:Kewajiban, uu:Larangan, uu:Kebolehan, uu:Kewenangan and uu:Sanksi
  (subclasses uu:SanksiAdministratif, uu:SanksiPidana, uu:SanksiPidanaTambahan) are all
  subclasses of uu:Norma. Inference is ON: ?n a uu:Norma matches every norm,
  ?s a uu:SanksiPidana also matches uu:SanksiPidanaTambahan.
- ?norma rdfs:label "Kewajiban — Pasal 51 ayat (1)"@id ; uu:expressed_in ?provision.
  The provision links back with uu:establishes_norm or uu:imposes_obligation.
- ?norma uu:applies_to ?aktor, where ?aktor is one of uu:SubjekDataPribadi,
  uu:PengendaliDataPribadi, uu:ProsesorDataPribadi, uu:SetiapOrang, uu:Korporasi,
  uu:BadanPengawas (or a data category, e.g. uu:DataPribadiSpesifik).
  Pengendali obligations that Pasal 52 extends to the Prosesor apply to BOTH actors.
- ?norma uu:sanctioned_by ?sanksi. It is usually on a norm, but may be on a provision that has
  no norm of its own (e.g. <{LAW_IRI}/pasal/52> uu:sanctioned_by ...).
- ?norma uu:has_exception ?provision (the provision that creates the exception, e.g.
  <{LAW_IRI}/pasal/50/ayat/1>). Exceptions are attached EITHER to the norm itself OR to the
  specific part of the provision they except (e.g. <{LAW_IRI}/pasal/43/ayat/1/huruf/a>
  uu:has_exception <{LAW_IRI}/pasal/50/ayat/1>). To find the exceptions to a norm, check both
  the norm and every part ?x uu:is_part_of* ?provision of the provision it is expressed_in.
- Deadlines (some obligations only): ?norma uu:tenggatJam ?jam (integer, hours) ;
  uu:tenggatTeks ?tenggat (@id wording, e.g. "paling lambat 72 jam"). The statutory wording
  may sit in another ayat of the same Pasal (e.g. "3 x 24 jam" in Pasal 32 ayat (2) for the
  Pasal 32 ayat (1) obligation).
- Sanctions: uu:jenisSanksi (@id, one value per kind, e.g. "denda administratif"),
  uu:dendaMaksimumRupiah (decimal), uu:dendaMaksimumPersenPendapatan (decimal, % of annual
  revenue), uu:penjaraMaksimumTahun (integer), uu:applies_to, uu:expressed_in.

Definitions and data categories:
- Pasal 1 terms: ?konsep a skos:Concept ; skos:prefLabel ?istilah ; skos:definition ?definisi ;
  rdfs:isDefinedBy ?angka. The Angka links back with uu:mendefinisikan.
- Data categories (Pasal 4): ?konsep a uu:KategoriDataPribadi ; skos:prefLabel ?label ;
  skos:broader uu:DataPribadiUmum or uu:DataPribadiSpesifik ; rdfs:isDefinedBy ?huruf.

Other links: uu:refers_to (cross-reference between provisions, incl. UUD 1945 at
<https://example.org/uu/data/uud/1945/pasal/28G/ayat/1>), uu:mendelegasikanKe (@id text, e.g.
"Peraturan Pemerintah", on the delegating provision).
Law metadata on <{LAW_IRI}>: rdfs:label, eli:title, eli:number, eli:date_document,
eli:date_publication, uu:penandatangan, uu:tempatDisahkan, uu:lembaranNegara,
uu:tambahanLembaranNegara, skos:exactMatch (its Wikidata item).

Text search: all labels and texts are Indonesian literals tagged @id. Match with
FILTER(CONTAINS(LCASE(STR(?x)), "lowercase indonesian keyword")). Prefer structural patterns
(classes, uu:applies_to, IRIs) over text search whenever the question allows it.
"""

OUTPUT_RULES = """\
Output rules:
- Return exactly one SPARQL 1.1 SELECT query and nothing else (no explanation). A ```sparql
  fence is allowed.
- The PREFIX lines for rdf, rdfs, owl, xsd, skos, eli and uu are added automatically if you
  leave them out.
- Read-only: no INSERT/DELETE/LOAD/CLEAR/DROP, no SERVICE, no FROM clauses.
- Use these variable names so the answer can cite results:
  ?ketentuan = IRI of the provision (Pasal/Ayat/Huruf/Angka) whose text is returned,
  ?norma = norm IRI, ?sanksi = sanction IRI, ?konsep = defined term or data category IRI,
  ?bagian = Bab/Bagian IRI, ?sumber = Penjelasan IRI,
  ?label = human-readable label, ?istilah = defined term, ?teks = statutory text.
- Always return the statutory text (?teks via uu:teks, OPTIONAL when it may be missing) and a
  label, so the answer can quote the law.
- For a question about who receives a notice, what a notice contains, or another statutory
  list, return the lead-in and its relevant child items via uu:has_part, with each item's IRI
  as ?ketentuan and its own uu:teks as ?teks. Keep the lead-in row for conditions or deadlines.
- Use DISTINCT when joins can repeat rows. Order results in reading order when it matters.
"""

FEW_SHOT_EXAMPLES: list[tuple[str, str]] = [
    (
        "Apa saja kewajiban Prosesor Data Pribadi?",
        """\
SELECT DISTINCT ?norma ?label ?ketentuan ?teks WHERE {
  ?norma a uu:Kewajiban ;
         uu:applies_to uu:ProsesorDataPribadi ;
         rdfs:label ?label ;
         uu:expressed_in ?ketentuan .
  OPTIONAL { ?ketentuan uu:teks ?teks }
  ?ketentuan uu:is_part_of* ?pasal .
  ?pasal a uu:Pasal ; uu:nomor ?no .
}
ORDER BY xsd:integer(?no) STR(?ketentuan)""",
    ),
    (
        "Apa yang dimaksud dengan Pengendali Data Pribadi?",
        """\
SELECT ?konsep ?istilah ?definisi ?ketentuan ?teks WHERE {
  ?konsep a skos:Concept ;
          skos:prefLabel ?istilah ;
          skos:definition ?definisi .
  FILTER(CONTAINS(LCASE(STR(?istilah)), "pengendali data pribadi"))
  OPTIONAL { ?konsep rdfs:isDefinedBy ?ketentuan . ?ketentuan uu:teks ?teks }
}""",
    ),
    (
        "Apa isi Pasal 20?",
        f"""\
SELECT ?ketentuan ?label ?teks WHERE {{
  ?ketentuan uu:is_part_of* <{LAW_IRI}/pasal/20> ;
             rdfs:label ?label ;
             uu:teks ?teks .
}}
ORDER BY STR(?ketentuan)""",
    ),
    (
        "Apa sanksi pidana atas pelanggaran larangan dalam Pasal 65?",
        f"""\
SELECT DISTINCT ?norma ?label ?sanksi ?ketentuan ?teks ?dendaMaksimumRupiah ?penjaraMaksimumTahun
WHERE {{
  ?norma a uu:Larangan ;
         rdfs:label ?label ;
         uu:expressed_in ?asal ;
         uu:sanctioned_by ?sanksi .
  ?asal uu:is_part_of* <{LAW_IRI}/pasal/65> .
  ?sanksi a uu:SanksiPidana ;
          uu:expressed_in ?ketentuan .
  OPTIONAL {{ ?ketentuan uu:teks ?teks }}
  OPTIONAL {{ ?sanksi uu:dendaMaksimumRupiah ?dendaMaksimumRupiah }}
  OPTIONAL {{ ?sanksi uu:penjaraMaksimumTahun ?penjaraMaksimumTahun }}
}}
ORDER BY ?label ?ketentuan""",
    ),
    (
        "Apa saja jenis sanksi administratif dan berapa denda maksimumnya?",
        """\
SELECT ?sanksi ?label ?ketentuan ?teks ?dendaMaksimumPersenPendapatan
       (GROUP_CONCAT(DISTINCT ?jenis; separator="; ") AS ?jenisSanksi)
WHERE {
  ?sanksi a uu:SanksiAdministratif ;
          rdfs:label ?label ;
          uu:expressed_in ?ketentuan ;
          uu:jenisSanksi ?jenis .
  OPTIONAL { ?ketentuan uu:teks ?teks }
  OPTIONAL { ?sanksi uu:dendaMaksimumPersenPendapatan ?dendaMaksimumPersenPendapatan }
}
GROUP BY ?sanksi ?label ?ketentuan ?teks ?dendaMaksimumPersenPendapatan""",
    ),
    (
        "Data pribadi apa saja yang termasuk data pribadi yang bersifat spesifik?",
        """\
SELECT ?konsep ?label ?ketentuan ?teks WHERE {
  ?konsep a uu:KategoriDataPribadi ;
          skos:broader uu:DataPribadiSpesifik ;
          skos:prefLabel ?label .
  OPTIONAL { ?konsep rdfs:isDefinedBy ?ketentuan . ?ketentuan uu:teks ?teks }
}
ORDER BY STR(?ketentuan)""",
    ),
    (
        "Bagaimana penjelasan Pasal 10?",
        f"""\
SELECT ?ketentuan ?label ?sumber ?teks ?cukupJelas WHERE {{
  ?sumber a uu:Penjelasan ;
          uu:menjelaskan ?ketentuan ;
          uu:teks ?teks .
  ?ketentuan uu:is_part_of* <{LAW_IRI}/pasal/10> .
  OPTIONAL {{ ?ketentuan rdfs:label ?label }}
  OPTIONAL {{ ?sumber uu:cukupJelas ?cukupJelas }}
}}
ORDER BY STR(?ketentuan)""",
    ),
    (
        "Apa saja hak Subjek Data Pribadi dan apakah ada pengecualiannya?",
        """\
SELECT DISTINCT ?norma ?label ?ketentuan ?teks ?pengecualian ?teksPengecualian WHERE {
  ?norma a uu:Hak ;
         uu:applies_to uu:SubjekDataPribadi ;
         rdfs:label ?label ;
         uu:expressed_in ?ketentuan .
  OPTIONAL { ?ketentuan uu:teks ?teks }
  OPTIONAL {
    ?norma uu:has_exception ?pengecualian .
    OPTIONAL { ?pengecualian uu:teks ?teksPengecualian }
  }
}
ORDER BY STR(?ketentuan)""",
    ),
    (
        "Pasal apa saja yang mengatur larangan dalam penggunaan Data Pribadi?",
        """\
SELECT ?bagian ?judul ?ketentuan ?label ?teks WHERE {
  ?bagian a uu:Bab ;
          eli:title ?judul .
  FILTER(CONTAINS(LCASE(STR(?judul)), "larangan"))
  ?pasal a uu:Pasal ; uu:is_part_of+ ?bagian ; uu:nomor ?no .
  ?ketentuan uu:is_part_of* ?pasal ;
             rdfs:label ?label ;
             uu:teks ?teks .
}
ORDER BY xsd:integer(?no) STR(?ketentuan)""",
    ),
    (
        "Apa pengecualian terhadap kewajiban dalam Pasal 43?",
        """\
SELECT DISTINCT ?norma ?label ?ketentuan ?teks ?pengecualian ?teksPengecualian WHERE {
  ?norma a uu:Kewajiban ;
         rdfs:label ?label ;
         uu:expressed_in ?asal .
  FILTER(CONTAINS(LCASE(STR(?label)), "pasal 43"))
  {
    ?norma uu:has_exception ?pengecualian .
    BIND(?asal AS ?ketentuan)
  } UNION {
    ?ketentuan uu:is_part_of* ?asal ;
               uu:has_exception ?pengecualian .
  }
  OPTIONAL { ?ketentuan uu:teks ?teks }
  OPTIONAL { ?pengecualian uu:teks ?teksPengecualian }
}
ORDER BY STR(?ketentuan)""",
    ),
    (
        "Berapa batas waktu pemberitahuan jika terjadi kegagalan Pelindungan Data Pribadi?",
        """\
SELECT DISTINCT ?norma ?label ?jam ?tenggat ?ketentuan ?teks WHERE {
  ?norma uu:tenggatJam ?jam ;
         uu:tenggatTeks ?tenggat ;
         rdfs:label ?label ;
         uu:expressed_in ?ketentuan .
  ?ketentuan uu:teks ?teks .
  FILTER(CONTAINS(LCASE(STR(?teks)), "kegagalan"))
}""",
    ),
]


def _format_examples() -> str:
    return "\n\n".join(
        f"Question: {question}\nSPARQL:\n{query}" for question, query in FEW_SHOT_EXAMPLES
    )


FEW_SHOT_TEXT = _format_examples()

# Templates hold no literal braces: SPARQL, schema and examples are passed as variable values.

SPARQL_GENERATION_SYSTEM = """\
You translate questions about Indonesian Law No. 27 of 2022 on Personal Data Protection
(UU PDP) into SPARQL 1.1 SELECT queries for an Ontotext GraphDB repository.

Prefixes:
{prefixes}

Ontology schema (Turtle, uu: classes and properties):
{schema}

Modelling notes:
{notes}

{rules}

Examples:
{examples}
"""

SPARQL_GENERATION_HUMAN = """\
Question: {prompt}
SPARQL:"""

SPARQL_GENERATION_TEMPLATE = ChatPromptTemplate.from_messages(
    [("system", SPARQL_GENERATION_SYSTEM), ("human", SPARQL_GENERATION_HUMAN)]
)

SPARQL_FIX_HUMAN = """\
The SPARQL query below, written for this question, failed.

Question: {prompt}

Query:
{generated_sparql}

Error:
{error_message}

Return a corrected SELECT query that answers the question. Follow the output rules; return
only the query."""

SPARQL_FIX_TEMPLATE = ChatPromptTemplate.from_messages(
    [("system", SPARQL_GENERATION_SYSTEM), ("human", SPARQL_FIX_HUMAN)]
)
