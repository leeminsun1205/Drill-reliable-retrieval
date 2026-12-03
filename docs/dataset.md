# Dataset

## Local dataset layout

```text
data/
  dataset/
    raw/
      legal-corpus.parquet  # original benchmark when available locally
    json/
      legal-corpus.json
      public_test.json
      private_test.json
    parquet/
      legal-corpus.parquet
      train.parquet
  laws/
    <id>.txt
  stats/
    corpus_stats.json
    dataset_validation_v1.json
    article_metadata_audit.json
    article_metadata_audit.tsv
    article_number_review.tsv
    body_restoration.json
    legal_source_inventory.tsv
    metadata_verification.json
    verification_pending.tsv
    history/
  cache/
    vbpl/
```

Both local corpus formats contain the same enriched version, including the
25 reviewed body restorations. JSON is the editable source. Run the exporter
from the repository root to regenerate and verify the Parquet file.

```bash
python scripts/export_corpus_parquet.py
```

The exporter checks document and article ID order against an existing enriched
destination and verifies full row equality with JSON before replacing it. For
an initial export, use a new path outside `data/dataset/raw/`. Both formats
store `law_name` at the document level and `article_number` and `article_title`
in each `content` item. The latter two fields are strings.

The measured enriched corpus contains 2,157 named documents and 59,636 unique
article IDs, with 59,627 nonblank bodies, 59,355 nonblank numbers, and
58,798 nonblank titles. All 2,505 distinct train gold aids have bodies.
The train, public, and private files contain 2,190, 312, and 627 queries
respectively. `data/stats/corpus_stats.json` records the counts and hashes.

The local Parquet export replaced the original benchmark file at the same
path. In a direct comparison, 40 article bodies and the `law_id` of the
social-insurance draft at `id=639` differed from the original. All document
IDs, article IDs, their order, and the train file hash matched. The original
benchmark corpus remains the input for reproducing historical metrics and is
available at the Kaggle input path below. The measured SHA-256 of the
replaced file was
`abd2a112955ae9552c3cc0165f8117e138fb35ef52797456afdb36740dace501`.

The consolidation moved 2,104 nonempty legal texts into `data/laws/` and
removed 2,083 empty TXT placeholders. There is one TXT per available ID.
The inventory includes the new path, former path, and SHA-256, and lists
53 documents without a local text. Historical source paths can be resolved
through that inventory. The historical reports in `data/stats/history/`
record earlier enrichment decisions. The VBPL snapshot remains available
in `data/cache/vbpl/` for source regeneration.

The regenerated article audit checks 58,798 titled records in the maintained
JSON against the consolidated TXT directory. It reports one number difference
for the previously verified Điều 72 in `id=829` and two title differences
against local TXT. The additional title difference in `id=1257` is the
truncated last letter of “Khiếu nại, tố cáo” in the TXT heading.

## Legal RAG data audit and versioning

The 2026-12-03 read-only audit verified decoded equality between the local
enriched JSON and Parquet. Both contain 59,636 unique `aid` values and 59,627
nonblank bodies. `id=2147` has an empty article list. There are 281 blank
article numbers and 838 blank article titles. All 2,505 distinct gold aids in
the labeled queries resolve to nonblank bodies and article numbers. Seven of
these gold aids have blank titles. The 53 documents without local TXT sources
are tracked in the source inventory. `data/stats/verification_pending.tsv`
lists 47 documents for source/body/coverage/metadata review, including 18 aids
with open metadata review in 17 documents.

The same audit found 227 duplicate-body groups covering 590 nonblank articles
after NFC and whitespace collapse, and 87 repeated-number groups covering 482
records when grouping by document ID and stripped, nonblank article number.
There were 264 bodies containing a literal `\s`. Group membership is a review
signal. Preserve each `aid`, inspect the matching source and record decisions
about genuine duplicates, amendment fragments, merged articles and formatting
artifacts individually.

| Local input measured on 2026-12-03 | SHA-256 |
| --- | --- |
| `data/dataset/json/legal-corpus.json` | `ef4b1360a9e884fad1337a581cdff2aa19b819eb02b0d4281397cdd6b5536939` |
| `data/dataset/parquet/legal-corpus.parquet` | `86020c732784d3f65085230a7279263afc5cb5dff9832ef35ddfc6ad456b6ce0` |
| `data/dataset/parquet/train.parquet` | `eda60aa24d6237e86052cb0150540bd8b46771d0dce080589936ac4256f9ff0e` |

The [Phase 1 manifest](../configs/data/drill_v1.json) pins raw and enriched
paths, schema versions, SHA-256 digests and lineage. It references the
existing source inventory, restoration and metadata review reports so their
article-level findings can be reused. Manifest paths are resolved from the
repository root. Run the read-only validation there.

```bash
python scripts/validate_data.py --manifest configs/data/drill_v1.json
```

The report verifies the file hashes, nested row schemas, unique document and
article IDs, query ID separation, nonblank gold bodies, and decoded JSON/Parquet
equality. The ordered identity digest is SHA-256 of compact JSON containing
`[[doc_id, [aid, ...]], ...]` in corpus order, including empty documents.
With the verified raw file available, validation also compares this mapping
directly between raw and enriched. A new release should publish a separate
manifest with the new file hashes, lineage and any verified data changes.

The manifest run on the current local snapshot passed for 2,157 documents,
59,636 articles and 2,190 labeled queries. It also validated 312 public and
627 private queries, with no duplicate IDs across files. There were no
missing or blank gold articles. The three rows containing repeated gold IDs
remain supported by the existing stable deduplication in the loader. The
official raw file was unavailable locally, so the run checked the enriched
ID digest against the pinned snapshot and recorded `raw_ordered_id_match`
as `null`. Save reports to `data/stats/dataset_validation_v1.json` for local
inspection. Index-to-article checks are part of validating the retrieval
artifact against this manifest in Phase 2. [Execution](execution.md#validate-a-pinned-dataset-snapshot)

### Citation metadata policy

| Evidence condition | Metadata usable for display |
| --- | --- |
| An article is matched to the source text and the revision is established | Show its verified article number and title where present, with the source URL and revision/date when verified. |
| The article remains in the verification queue, has conflicting headings, or has only corpus metadata | Cite the stable `aid` and available corpus identifier. Leave uncertain fields empty or explicitly marked unverified. |
| Only the corpus body is available | Treat it as benchmark evidence. Claims about the official text or current effective status require source evidence. |
| The source is a known draft | Display the draft status and date when verified. `id=639` is one documented case. |

Verify issuance and effective status separately from title/body matching.
Serving-time filtering for draft or unresolved sources belongs in serving
configuration and evaluation. Benchmark eligibility follows the official
IDs. [Source verification history](dataset.md#raw-legal-corpus)

## Persisted train/development partition statistics

The official 2,190 labeled queries are partitioned by the persisted seed-42
development IDs stored in
`results/pool50_epoch1_lightgbm_feature_screen.tar.gz` under
`selected_reranker_dev_run/split_dev_qids.json`. A direct local measurement on
2026-11-02 produced 1,752 supervised-training queries and 438 development
queries. Whitespace-delimited question counts are respectively
average/minimum/maximum `19.78/6/45` and `19.46/11/45`. Relevant-article counts
are `1.34/1/9` and `1.35/1/7`. After stable per-query deduplication, the
partitions contain 2,343 and 593 query–article relevance assignments. Combined
question-length values reproduce the official train statistics
(`19.71/6/45`).

The measured local input SHA-256 is
`eda60aa24d6237e86052cb0150540bd8b46771d0dce080589936ac4256f9ff0e`;
the persisted development-QID JSON member SHA-256 is
`32d08a722c8d02f7dde1432fcd832562187eecc73e1ed4f80c2f1d66bc838ffa`.
These are measured project values, while public/private relevance aggregates
remain published external statistics.

## Official test queries

The post-competition public and private query files are JSON arrays. Each row
contains `question`, an empty `relevant_laws` list, and either `id` or `qid`:
the inspected public file uses `id`, while the inspected private file uses
`qid`. Loaders normalize either identifier to internal `qid`; official output
always uses `qid`. Empty labels are not evaluation gold and must not be used to
tune the retrieval or output-selection policy.

## Raw legal corpus

The original benchmark's Kaggle input path is:

```text
/kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet
```

Each corpus row represents a legal document:

```text
id: int
law_id: str
content:
    list[
        {
            aid: int,
            content_Article: str
        }
    ]
```

A direct full-corpus count on 2026-10-01 found 2,157 document rows and 2,157
unique, non-blank `law_id` values, with no duplicated `law_id`. Of these, 2,156
documents contain at least one non-blank article. The remaining document,
`94/2015/QH13`, has an empty `content` list and therefore contributes no article
to retrieval. The corpus contains 59,636 raw article records / unique aids,
59,628 of which have non-blank `content_Article`; the other eight blank articles
are excluded by the normal loader. Thus a title-enrichment effort has 2,157 law
identifiers to resolve if it audits every raw document, or 2,156 retrieval-active
laws if it targets only documents with indexable articles.

A local check on 2026-11-30 compared the decoded rows from the original
Parquet, the raw JSON copy, and the initial formatted JSON before adding
metadata fields. All three had identical document and article records,
including article order, body strings, and the same eight blank records.

A later audit after manual enrichment found the same ordered 59,636
`(id, aid)` pairs in the formatted corpus and both raw files. The formatted
corpus had no duplicate, added, removed, or reassigned `aid` values. Six
article bodies differed from the raw JSON. In `id=47`, the raw fragment at
`aid=1257` is included in the formatted body at `aid=1256` after comparison
normalization. `aid=1257` is still present with a blank body and is absent
from all 2,190 training label lists. This gives 59,627 nonblank formatted
bodies versus 59,628 in the raw corpus.

The maintained `data/dataset/json/legal-corpus.json` has `law_name` at the
document level and `article_number` and `article_title` at the article level.
Unknown `law_name`, `article_number`, and `article_title` values are stored
as `""`. A verified number can accompany an empty title when the source
prints a number and immediately starts the article body.
The export initially assigned `article_number` from the one-based position in
the document's `content` array and stored it as a JSON string. Position-derived
values require source verification before use as legal citations or authoritative
reference targets. The string type supports verified identifiers such as `8a`.

For `id=47` (`100/2019/NĐ-CP`), the project owner identified a numbering
offset after the empty record `aid=1257`. The local formatted export records
`article_number` values `12` through `86` for `aid=1258` through `aid=1332`,
previously numbered `13` through `87`. The empty record retains its blank
`article_number` and its original position. The new range starts and ends at
the corresponding headings in `data/laws/47.txt`. The strict count check
reports 86 TXT headings and 87 corpus records for this document.

For `id=322` (`43/2013/QH13`), the formatted corpus was corrected from
`article_number` values `14`–`73` to `13`–`72` for `aid=9623`–`9682`.
The new endpoints match the headings for *Chi phí trong đấu thầu* and
*Bảo đảm thực hiện hợp đồng* in `data/laws/322.txt`. A second correction
shifted `aid=9691`–`9707` from `article_number` values `82`–`98` to `80`–`96`.

For `id=436` (`114/2021/NĐ-CP`), `aid=12493`–`12533` were renumbered from
`59`–`99` to `60`–`100`. Both endpoint titles match the headings in
`data/laws/436.txt`.

For `id=553` (`25/2008/QH12`), `aid=15895`–`15944` were renumbered from
`4`–`53` to `3`–`52`. The new first and last numbers match the headings
in `data/laws/553.txt`.

For `id=747` (`66/2015/NĐ-CP`), `aid=20271`–`20285` were renumbered from
`2`–`16` to `3`–`17`. All 15 updated numbers and titles match the headings
in `data/laws/747.txt`.

For `id=751` (`66/2006/QH11`), `aid=20396`–`20589` were renumbered from
`10`–`203` to `9`–`202`. The separate records at `aid=20395` and `aid=20396`
now share `article_number=9`; each contains a fragment of Điều 9 in
`data/laws/751.txt`.

For `id=768` (`23/2004/QH11`), `aid=21234`–`21268` were renumbered from
`70`–`104` to `69`–`103`. Both `aid=21233` and `aid=21234` contain parts of
Điều 69 in `data/laws/768.txt` and now share `article_number=69`.

For `id=980` (`74/2014/QH13`), `aid=27146`–`27216` were renumbered from
`10`–`80` to `9`–`79`. The new first and last numbers and titles match
the headings in `data/laws/980.txt`.

For `id=2003` (`50/2005/QH11`), `aid=52325`–`52463` were renumbered from
`83`–`221` to `84`–`222`. Both endpoint titles match the headings in
`data/laws/2003.txt`.

The normal retrieval unit is an article, not the complete document. Flatten the
corpus deterministically to:

```text
aid
law_id
content_Article
```

Document-level indexing is allowed only for an explicitly documented
document-level experiment.

### Local title enrichment

Place a UTF-8 source text in `data/laws/<id>.txt`, where `<id>` is the numeric
document `id` in the formatted export. Use `python scripts/fill_article_titles.py 0`
from the repository root for document `0`. Add `--dry-run` to preview the
matches before saving.

#### Aligning article numbers against a source TXT

Preview a single document with `python scripts/align_article_numbers.py 1027`.
It defaults to `data/laws/<id>.txt`. Add `--apply` to save the proposed
article numbers and fill eligible blank titles in the formatted corpus.

The aligner compares normalized bodies without using the stored corpus
`article_number` as evidence. It requires at least one unique exact match,
consistent source order, and at most three records of count difference or
position displacement. It matches between exact anchors in order, and keeps
only mappings shared by equally scored alignment paths. It accepts periods,
colons and commas as heading separators, optional spaces before the
separator, and number-only headings. Adjacent copies with
the same heading and a one-character or empty placeholder body are collapsed.
Other duplicate or nonconsecutive TXT numbering is flagged for review.

- If several adjacent corpus records are found as ordered fragments of one
  source article, assign that article's number to each record.
- If several adjacent source bodies occur within one corpus record, assign
  the first article's number and report every source number in the group.
  Each fragment must have at least 24 normalized characters and the combined
  fragments must cover at least 60% of the longer body.
- If a corpus body has an exact prefix of at least 80 normalized characters
  and a removed stretch of at least 32 characters near a formula marker, its
  number can be matched from the surviving text. An exact suffix can follow
  the removed stretch. The report lists source articles with no mapped record.

Other one-to-one matches can use a 90% similarity threshold, with additional
shared text near an edge. General fuzzy matching is limited to 6,000 characters
per body. The command preserves existing nonblank titles (reporting conflicts),
and leaves titles blank when they would duplicate the full body. It does not
alter `aid`, article bodies, record order, or review lists.

#### Auditing all stored article titles and numbers

Run `python scripts/audit_article_metadata.py` from the repository root.
It checks every nonblank title in the formatted export against
`data/laws/<id>.txt`. Add `--id 293` to check
one document. The default reports are `data/stats/article_metadata_audit.tsv`
and `data/stats/article_metadata_audit.json`. With `--id`, the default names
end in `_selected.tsv` and `_selected.json`.

The audit checks normalized body equality independently of the stored
article number. When exact comparison gives no answer, it scores the
matching heading and other candidate bodies by multiset Sørensen–Dice
similarity over character 5-grams. Candidate selection uses the stored
heading and number plus passages shared with the body. A nonexact
alternative needs a source with an exact anchor elsewhere, at least 92%
similarity, a 10-point lead over the stored heading, and a five-point lead
over the next alternative. The report keeps source line numbers and flags
quoted amendments, fragments, and competing bodies for review. A body
that resembles an already verified article is reported as a body conflict
when its own heading is present in the source. The command uses local
files only and reads the corpus without modifying it.

The summary also reproduces the previous heading-only cohort for complete
documents. These are records for which the old parser found the stored
number and title but no unique exact body match. The cohort histogram
scores the body against that stored heading instead of the best alternative.
Similarity measures shared text and cannot establish legal identity by
itself.

The measured local run checked 58,760 titled records in 2,053 documents
in 44.41 seconds. In the previous cohort of 4,129 records, similarities
were at least 95% for 3,381, 90% to under 95% for 267, 80% to under 90% for
139, 60% to under 80% for 95, and below 60% for 247. The new checks
supported the existing article for 4,064 records by exact matches,
variants, fragments, or quoted amendments. One body conflict and 64
heading-only records remained in the automated cohort report.
Of the 247 records below 60% on the old comparison, 157 were text
fragments, 62 matched quoted amendments, four became exact matches
after recognizing their source headings, and three had similar bodies
under the same heading. The other 21 had heading evidence only.

That run produced zero proposed number changes, one cross-article
body conflict, and one title mismatch. The body at `aid=22581` resembles
Điều 49 in the local TXT, but the published consolidated text places the
corpus wording in Điều 72. The title mismatch at `aid=10166` reproduces
the local TXT spelling error already corrected using the original
gazette. Another 963 records lacked a reliable alignment, and 265 had
no parseable local source. The audit measures coverage against these
inputs and leaves their source text and the corpus unchanged. See the
[consolidated text of Điều 72](https://datafiles.chinhphu.vn/cpp/files/vbpq/2021/04/10bgtvt.signed.pdf#page=42)
and [the original heading of Điều 167](https://congbao.chinhphu.vn/tai-ve-van-ban-so-131-2021-nd-cp-36470-39262?format=pdf).

The follow-up reviewed the 21 low-similarity records with heading evidence
only, the 79 records in `id=829`, and the numbered records flagged for
missing or ambiguous evidence. It checks the body against its enclosing
article when the source quotes another instrument, and uses the first verified
article when a corpus record combines several. For example, `id=287` assigns
four formerly position-numbered fragments to Điều 1. In `id=2151`,
`aid=59592` starts at Điều 16 and also contains text from Điều 17–19.
In `id=829`, the published Điều 72 confirms the body of `aid=22581`
and gives its title as “Điều kiện công nhận đạt yêu cầu”. The automated
audit still proposes a different number for that record because its local TXT
has a conflicting body and heading. See the
[published consolidated text](https://datafiles.chinhphu.vn/cpp/files/vbpq/2021/04/10bgtvt.signed.pdf#page=42).

The measured pass changed metadata for 313 records in 71 documents. Both
derived exports received 36 verified renumberings and 47 title edits. It
cleared 245 positional numbers on non-article records and 18 numbers in
17 documents where the evidence was insufficient. The formatted export
has 59,355 nonempty article numbers and 58,798 nonempty article titles.
The post-edit automated audit checks those 58,798 titles against local TXT.
The review records the old values, new values, evidence, and decisions in
`data/stats/article_number_review.tsv`. The 18 unresolved records are listed in
`data/stats/verification_pending.tsv`. Both exports preserve the ordered
59,636 `aid` values, their pre-review body digests, and all 2,505 distinct
training-label `aid` values. The reference graph's position-based numbering
does not consume these metadata edits.

On a local read-only check of 118 IDs in `remain.txt`, 47 documents matched
all records and source headings, and 37 had partial alignment. The aligner
found proposed number changes for 23 documents. Of the 34 rejected documents,
19 had irregular TXT numbering and 15 lacked an exact anchor. In `id=1329`,
the aligner matched the surviving prefix of Điều 9 and reported Điều 10–12
as unmatched. This audit measured matching coverage, not annotation accuracy.

After review, the batch applied changes for 41 of those 118 documents and
removed those IDs from `remain.txt`, leaving 77. It supplied 41 law names,
corrected 66 article numbers, and filled 378 titles. Another 90 titles were
intentionally blank because they would duplicate the full body. The updated
documents included two split groups and six merged groups. Four already
aligned documents (`1190`, `1504`, `1600`, `1995`) stayed on the review list
because cross-checking the source revealed missing substantive text. All
59,636 ordered `aid` values were preserved.

A follow-up local review covered all 77 remaining documents. It filled 77
document names and 1,999 article titles and corrected 262 article numbers.
The review closed 45 IDs, leaving 32 in `data/stats/history/remain.txt` with missing or
incomplete text, a duplicate body replacing a different article, or an
empty record. The local audit `data/stats/history/remain_review.tsv` records the result
for each ID, the unmatched `aid` values, missing article numbers and source
provenance. Document `1703` returned to the list after comparison showed
that the corpus has only the first clause of Điều 61 in the attached quy chế.

This review also used evidence beyond the automatic aligner's three-record
window. It checked misspelled or omitted headings, matched the numbered
attachment when that is the scope captured by the corpus, and distinguished
outer provisions from provisions quoted in an amendment. Six wrong-source
TXT files were checked against the corresponding records in the local
`legacy-content.parquet` snapshot. Document `1597` was checked against the
[text of Decision 2899/QĐ-BTNMT dated 28 October 2022](https://luatvietnam.vn/co-cau-to-chuc/quyet-dinh-2899-qd-btnmt-bo-tai-nguyen-va-moi-truong-233510-d1.html).
For a merged record, the first article containing its text determines the
number. Whole omitted articles have no inferred `aid`. The follow-up
preserved all 59,636 `aid` values, their order and every `content_Article`
value. Its SHA-256 verification over ordered document IDs, law IDs,
`aid` values and bodies matched before and after the metadata writes.

A subsequent measured coverage audit counted 2,157 distinct `law_id` values
and 1,947 nonblank `law_name` values. Every named document contains at least
one nonblank `article_number`. The only named records with both article
fields blank are `aid=1257` (an empty fragment) and `aid=33919` (a preamble).
Of the named documents, 1,817 have titles on every record, 73 have titles on
some records, and 57 have every title blank. In 51 of those 57 documents,
each would-be title repeats the article body. Across all named documents,
290 records have blank titles. Source comparison found 252 repeated bodies,
15 headings without separate title text, and 11 records with separate source
titles that were not yet populated.

Name coverage measures field presence. The audit found that `id=1205`
stored the title of a different Decision 436/QĐ-TTg. Its article bodies point
to the [decision dated 25 April 2023 on Viet Nam–Republic of Korea social insurance](https://chinhphu.vn/?classid=2&docid=207797&pageid=27160).
The project owner corrected the metadata and source TXT. The three article
bodies match the text printed on their respective heading lines, so their
title fields are intentionally blank.

A follow-up filled all 11 verified separate titles in seven documents. The
write changed only those title fields and left 279 blank title fields across
named documents at that point. The review found a numbering offset in
`id=672`, where `aid=18461`
contains the bodies of Điều 27 and Điều 28. The following records
`aid=18462..18488` stored numbers 28–54 for bodies of Điều 29–55. The
subsequent repair changed those 27 numbers and the four mismatched titles
in `aid=18462..18465`. It assigned Điều 27 to the record containing both
Điều 27 and Điều 28. The aligner now accepts a standalone heading such as
`Điều 32` without a separator.

The same reviewed batch supplied 64 document names and 643 previously blank
article titles using local TXT files. Document identity was checked using
unique substantive body matches independently of the stored numbering. The
batch assigned titles when the verified source body and stored number agreed,
with additional manual checks for short or merged bodies. It also removed
issuer text appended to the names of `id=1242` and `id=2081`.

At this stage the corpus had 2,011 named documents. Of the 146 remaining
unnamed documents, 92 had a nonempty local TXT and 54 did not.
The pass found 715 blank title fields in named documents. Among these, 300 were
confirmed duplicate text or source headings without separate titles, and
407 needed further source review. `data/stats/history/remain.txt` tracks the 32 unresolved
documents selected in the earlier pass. The new batch also identified
truncated bodies at `aid=12865` (`id=454`, Điều 6 before a table) and
`aid=28772` (`id=1059`, Điều 9 before a formula). Both documents lose
subsequent articles and were outside that pass's three-record window.

The before/after digest over document IDs, law IDs, ordered aids and body
values matched. A check of the formatted export against `train.parquet`
found all 2,505 distinct relevance aids from 2,190 queries present with
nonblank bodies.

The final enrichment pass filled the remaining 146 document names, added
929 article titles and corrected 25 article-number fields. For 134 names it
used local TXT or a current or legacy snapshot candidate selected by
distinctive body matches. The last 12 names were resolved with source review.
The matched records for `id=639` and `id=2027` are drafts with incomplete
promulgation fields. Their names identify them as drafts.
See the [social insurance draft](https://cdn.thuvienphapluat.vn/uploads/tintuc/2023/06/01/03%20D%E1%BB%B1%20th%E1%BA%A3o%20Lu%E1%BA%ADt%20BHXH%20%28s%E1%BB%ADa%20%C4%91%E1%BB%95i%29.docx)
and [National Assembly discussion of the draft guarding law](https://quochoi.vn/tintuc/Pages/tin-hoat-dong-cua-quoc-hoi.aspx?ItemID=84798).
Local source provenance and all metadata changes from the pass are listed in
`data/stats/history/metadata_enrichment.json`.

The formatted corpus now has 2,157 named documents and 57,968 article
records with titles. Its 1,668 blank titles include 528 verified duplicate
texts or headings without a separate title. Another 1,126 need further
numbering or source review. The remaining 14 are preambles, empty records,
missing bodies, or formatting and boundary exceptions. These counts are
recorded in `data/stats/history/metadata_title_audit.tsv`.

The initial body-restored export applied 24 source-verified text insertions
across 22 documents. Document and article IDs kept their original order, and
each original body was a substring of the corresponding restored body.
`data/stats/body_restoration.json` records source and original-body
hashes, exact text insertions, and review status for the 34 previously
flagged documents. The restored version addresses all previously identified
gaps in 10 of these documents. Twelve other documents gain verified text and
still lack whole articles. The other 12 remain under review, including a
duplicate body and gaps without a unique insertion point or existing article
ID. The maintained JSON incorporates this work and the later Điều 59 correction.

Measured by distinct document ID, 85 documents still have titles or numbers
that require source verification. The restored-body review leaves 24
documents open, and the metadata renumbering pass records five other
documents with an unmapped Điều 2. These three groups do not overlap, giving
114 documents with substantive work pending in the recorded reviews.
`data/stats/history/remain.txt` still lists the 32 documents from the earlier corpus pass.

A follow-up verified all 2,157 document names. It found 2,148 records with
matching body evidence and matching or equivalent names, including seven
whose source heading layout required manual review. Nine names were
confirmed against published source records. Eight stored names were cleaned
to remove publisher or issuer wording, or to match the published title.
`data/stats/history/law_name_verification.tsv` records the evidence for every document.

The follow-up added 719 article titles and corrected 521 article-number
fields. Its checks distinguish the promulgating provision from a numbered
attachment and match fragments to verified bodies. Records in instruments
that use sections or points without separate articles remain titleless.
The metadata queue fell from 1,126 records in 85 documents to 140 records in
38 documents. The public draft checked for `id=639` differs from the
benchmark wording in some provisions. The review applied only separately
verified mappings for that draft. See the
[published draft text](https://xaydungchinhsach.chinhphu.vn/toan-van-du-thao-luat-bao-hiem-xa-hoi-sua-doi-119230317095523224.htm).

`data/stats/metadata_verification.json` records the source for the changes.
`data/stats/verification_pending.tsv` includes the remaining metadata and body
findings by ID and aid. The raw JSON and Parquet both contain identical
Điều 58 bodies at `aid=31698` and `aid=31699` in `id=1163`. The latter
occupies the position between the source-matched Điều 58 and Điều 60.
The body-restored export now replaces that copy with the complete four-clause
Điều 59 and sets its number and title from the original decree. The manifest
records this as a replacement in addition to the 24 previous insertions.
The original Kaggle Parquet retains the duplicate. Both local exports
include the verified replacement and the same 59,636 article IDs in order. See the
[original decree in Công báo](https://congbao.chinhphu.vn/tai-ve-van-ban-so-41-2018-nd-cp-26145-21817#page=49).

`aid=40359` in `id=1504` still lacks a verified insertion point for the end of
Điều 6. For `id=2008`, the last supplied record, `aid=52679`, ends at the
introduction to the first table in Điều 44. The source continues through
Điều 71. Điều 45–71 lack existing corpus IDs. See the
[Ministry of Health source](https://kcb.vn/upload/2005611/20210723//THONG-TU-HUONG-DAN-HOAT-DONG-TRUYEN-MAU-SO-26.2013.TT_.BYT_16.9.13.pdf#page=34).

After verifying the 28 May 2023 draft revision for `id=639`, both formatted
exports gained its 73 remaining titles. At that point, the formatted benchmark
had 58,760 nonblank article titles. The verification queue had 67 article
records in 37 documents with unresolved numbers or titles and 66 distinct
documents including the recorded body and unmapped-article findings.

A read-only source check selected the 1,924 formatted documents in which
every record already had a title. Their 57,356 records included 52,051
with both the stored heading and normalized body supported by a local
source, and 4,126 with the stored heading present but no exact body match.
The comparison uses headings from the two source folders, now under `data/laws/`, NFC, case
folding, and alphanumeric-only body keys. A body match inside a quoted
amendment requires inspection of the enclosing article before it can be
used as evidence.

Source review corrected 146 article numbers and 23 titles in seven of
those documents in both derived exports. For example, `aid=58918` maps
to Điều 48 of the election law, and the preceding record contains Điều 47
after the body of Điều 46. The review preserves the numbering printed in
the source even when it repeats or runs out of order. It assigns fragments
inside a quoted amendment to the enclosing article. The reviewed changes
and source links are recorded in `data/stats/metadata_verification.json`. See the
[original election law](https://pbgdpl.quangninh.gov.vn/wp-content/uploads/2026/01/Luat-Bau-cu-DBQH-DBHDND-85_2015_QH13_282376.pdf#page=25).

After the changes, 52,171 records matched both body and heading, 4,129
matched the heading alone, and 1,009 lacked a matching local heading.
The other 47 apparent disagreements were checked individually. Forty-six
were quoted headings inside a verified enclosing article, and one was a
spelling difference between the local TXT and the official gazette. This
check does not cover documents with a blank title or certify the completeness
of the corpus bodies.

A read-only join against the saved checkpoint-1234 reranker predictions
covered the same 438 development query IDs as the archived split. All 14,193
distinct reranker candidate aids join to the formatted corpus and have a
document name. Of these, 13,925 also have a separate article title. This
measures metadata availability on the frozen candidates. Retrieval quality
with metadata has yet to be measured.

The formatted JSON SHA-256 was
`926a959e3d1fbd6856e7eacf180ed4ad7ed38913b72678681f612a466a0aa3c7`.
The complete results archive SHA-256 was
`abceb131eb131e92714376b49a284f147d3e185ce62790e079f97f4caf9c731f`.

To process an inclusive ID range, pass its first and last IDs. For example,
preview a batch from the VBPL TXT exports with:

```bash
python scripts/fill_article_titles.py 101 110 --source-dir data/laws --dry-run
```

Remove `--dry-run` to save the batch's changes in one atomic write. The command
checks heading counts for each document and reports skipped IDs with reasons.
If a document is skipped, the batch continues and exits with status 1 after
saving any successful changes. Single-ID runs use the same matching rules.

Add `easy` at the end for a single document whose remaining titles will be
reviewed manually:

```bash
python scripts/fill_article_titles.py 310 --source-dir data/laws --dry-run easy
```

The mode requires equal heading and record counts, agreement on position for
all unique exact body matches, and at least one title that the regular matcher
can fill or confirm as already correct. It then proposes titles for remaining
records by their position. The CLI marks each such proposal `positional (easy)`.
Remove `--dry-run` to save the empty fields. Existing titles and the remaining-ID report
are preserved. In a local dry run for `id=310`, one already-correct title
qualified under the regular rules and `easy` proposed 17 more by position.
When the proposed title equals the entire article body after comparison
normalization, `easy` reports it as `filled` and leaves `article_title` empty.
The CLI labels the outcome `title left empty (same as body)` and includes it
in the filled count. A local dry run for `id=567` reported this outcome
for Điều 2 and Điều 3.

A subsequent audit across all 59,636 formatted `aid` values found one
nonblank `article_title` identical to its full `content_Article`: `aid=10537`
in `id=349` (`145/2016/TT-BTC`). Its title was cleared. Comparison
normalization identified no additional duplicates in that audit.

To apply the same `easy` rules to every ID in `data/missing.txt`, run:

```bash
python scripts/fill_missing_titles.py
```

This command reads one numeric document ID per line and keeps the first
occurrence of each ID. It uses `data/laws/<id>.txt` and publishes successful
updates in a single atomic corpus write. It reports skipped IDs and returns
exit status 1 if any documents are skipped. Its counts distinguish written
titles, the subset matched by position, and intentionally blank titles.
`--dry-run` previews changes, and the command leaves both ID lists intact.
On a local copy of the corpus with 148 IDs in `missing.txt`, the command
updated all 148 documents in about two minutes, wrote 4,520 titles (338 by
position), and left 36 body-only articles intentionally blank.

To fill only complete documents from the crawl exports, run:

```bash
python scripts/fill_remaining_titles.py
```

By default the command reads `data/laws/<id>.txt` for every corpus document
from ID `181` onward. It saves a document only if the source verifies its name
and every article title. Otherwise it leaves that document untouched and
includes its ID in `data/stats/remain.txt`, one ID per line in ascending order. The
report is rebuilt each run. The command prints only the TXT filenames for
documents updated during that run. Use `--start-id` to select a different first
ID. With `--corpus`, the report is saved beside the selected formatted corpus.
This batch command continues to require equal counts, including when a
single-ID run has already filled some titles for a document in the report.
In a measured run on a working copy of the formatted corpus, the command
processed the 1,976 documents from `181` through `2156`, saved 1,362 complete
documents, and listed 614 unresolved IDs. The original corpus was unchanged.

The script fills an empty `law_name` from the uppercase title block immediately
below a standalone document-type line such as `THÔNG TƯ` or `NGHỊ ĐỊNH`.
Wrapped title lines are joined with spaces. An existing name is retained and
any difference from the extracted name is reported. The extracted names for
IDs `0`, `1`, and `2` matched the manually entered names exactly in a local
comparison.

The script normalizes the TXT to NFC before extracting standalone
`Điều N. Tiêu đề` lines with an integer `N`. Headings with a suffix such
as `1a` stay in the surrounding source text rather than starting a new record.
For `id=90` (`09/2021/TT-BTNMT`), this kept `Điều 9b`, `Điều 5a`, and
`Điều 5b` within the body of Điều 8 and produced 11 exact matches in a
local dry run. An alphabetic title can start immediately after the period.
For `id=38` (`88/2019/NĐ-CP`), this
recognizes `Điều 56.Thẩm quyền lập biên bản vi phạm hành chính` and the local
dry run matches all 59 articles.

For `id=309` (`01/2007/TT-BKHCN`), the source uses standalone `N. Title`
headings numbered 1–67 without the `Điều` prefix. A one-off import verified
that the full sequence matched the corpus `article_number` values, then
added the parser's expected prefix to those headings in a temporary copy.
The regular matcher filled the document name and all 67 titles in the
formatted corpus. It matched 66 bodies exactly and matched point 60
(`aid=9277`) at 93.45% character similarity against a longer source body.
The source and `data/stats/history/remain.txt` retained their original bytes.

Range and batch runs require the number of TXT headings to equal the number
of corpus article records, including blank records. The matcher compares
each source body with the target document's `content_Article` values after
NFC normalization, Unicode case
folding, and whitespace removal. The comparison also treats typographic
variants of hyphens, dashes, quotation marks and ellipses as equal. Digits,
Vietnamese diacritics and clause and point labels remain in the comparison.
A following standalone section or chapter heading ends the body. The first
pass matches unique, nonempty full bodies.

In a single-ID run (`python scripts/fill_article_titles.py <id>`), unequal
counts are allowed when the number of unique exact body matches exceeds 80%
of the larger count. The command reports the count discrepancy and fills
the exact matches, including matches shifted in position. Approximate
matching is disabled for unequal counts. A single-ID run never writes
`data/stats/history/remain.txt`. In a local dry run for `id=267` (`155/2020/NĐ-CP`), the
309 TXT headings yielded 263 unique exact matches across 311 corpus records
(84.6%). The other 48 corpus records were reported as missing. A range run
over the same ID rejected the unequal counts.

With equal counts, at least 30% exact matches, and agreement on
position for all exact matches, the script also considers unmatched bodies at
the same position. Both bodies
must be nonempty and unique, the source body must be unused by exact matching,
and `SequenceMatcher` with `autojunk=False` must give the normalized bodies
at least 85% character similarity. The CLI prints the similarity for each
approximate match. Missing matches, duplicate bodies, and conflicts with
existing titles are reported by `aid`. Only empty `article_title` fields are
updated.

A local comparison on 2026-12-02 found that the VBPL TXT for `id=126` and
`id=130` contains every numbered heading in corpus order. For `id=126`
(`37/2016/TT-NHNN`), 32 of 53 bodies matched exactly. The remaining 21
same-position pairs had 99.13–99.97% character similarity and differed in
details such as punctuation, spelling, or reference numbers. The source HTML
also uses images with empty `alt` values for the formulas in Điều 28, so
those images contribute no text to the TXT export. For `id=130`
(`03/2016/TT-NHNN`), 3 of 51 bodies matched exactly. Ignoring letter case
for the diagnostic increased equality to 42 of 51. The source HTML already
lacks some clause and point labels, for example in Điều 10 and Điều 26. All
48 pairs flagged as missing by the previous matcher had 97.76–99.83%
same-position similarity. Both documents fell below the former gate of more
than 70% exact matches. A dry run after the normalization and threshold changes
matched `id=126` at 33 exact and 20 approximate, and `id=130` at 43 exact and 8
approximate. All already saved titles agreed with the dry-run results for
these two documents. The crawl report from the earlier snapshot run retains
its original matching statistics.

The local source `data/laws/0.txt` for `14/2022/TT-NHNN` matched and filled
all 12 titles, including Điều 12, `Tổ chức thực hiện`. The source SHA-256 was
`8d01a3274f0b5294b919a29a9922ee10f84750efb1db17a140c136a724f4319e`.

A local diagnostic on 2026-11-30 compared the populated TXT files for IDs
`0` through `9` with the formatted corpus. Nine documents passed the heading
count check, covering 430 article records. Among them, 17 returned `missing`
at body matching despite all 17 already having a stored `article_title`.
Direct body diffs found 14 cases where the TXT body contained an extra
`Bổ sung` marker, two where the corpus ended in `./.` and the TXT ended in
`.`, and one where the TXT contained an extra point `d)` at the end of
Điều 32 of `11/2022/TT-NHNN` (`aid=43`). The body comparison keeps
punctuation and words, so each difference prevents an exact normalized match.

For document `id=11` (`19/2016/TT-NHNN`), the TXT and corpus both contain 33
articles. The TXT had an extra overdraft phrase inserted into `ngân hàng` in
Điều 1 (`aid=441`) and a trailing `Bổ sung` marker in Điều 27 (`aid=467`). Both
titles were already stored. Removing just those two insertions in a temporary
copy produced 33 matching bodies in a dry run.

A subsequent run with approximate matching on the populated TXT files for IDs
`0` through `16` found 25 approximate matches, all agreeing with existing
`article_title` values. For `id=11`, Điều 1 and Điều 27 matched at 87.5% and
99.7% similarity, respectively, after 31 exact matches. The heading counts
still differed for IDs `2` and `15`, which stopped at the count check.

A temporary partial-import diagnostic found three exact matches across five
corpus records for `id=15`, with four TXT headings, and three exact matches
across 25 corpus records for `id=39`, with 12 TXT headings. Both examples
fall below the threshold for a single-ID import with unequal counts.

For `id=59` (`08/2022/TT-NHNN`), the parser initially recognized 26 headings.
The headings for Điều 6, 7, 13, and 14 used `ê` followed by a combining grave
accent. Applying NFC before extraction recognized all four and produced 30
headings and 30 matches in a dry run (29 exact and one approximate). The
line for Điều 17 has an empty title. Both JSON files contain 30 records for
this document, with the body shown under Điều 17 in the TXT embedded in
`aid=1570`, whose formatted article number is `16`.

### External source pilot

On 2026-12-01, the public [Thư Viện Pháp Luật page](https://thuvienphapluat.vn/van-ban/Tien-te-Ngan-hang/Thong-tu-14-2022-TT-NHNN-ma-so-tieu-chuan-ngach-cong-chuc-chuyen-nganh-Ngan-hang-512679.aspx)
for document `id=0` (`14/2022/TT-NHNN`) exposed the document body and article
headings in its Nội dung tab. Its [member agreement](https://thuvienphapluat.vn/page/viewcontentleft.aspx?key=20)
restricts automated and systematic bulk collection. The bulk-source design
therefore depends on permitted acquisition from that publisher or another
permitted source.

A one-document dry run used the rendered [official VBPL print view](https://vbpl.moj.gov.vn/binhphuoc/Pages/vbpq-print.aspx?ItemID=156738).
The temporary TXT starts at the document type, joins the two heading lines
into an uppercase title, and ends before the signature block. It matched
12 of 12 corpus records, with ten exact body matches and two approximate
matches (`aid=3` and `aid=6`, similarity 0.999574 and 0.996008). All titles
and the document name agreed with the existing local annotations. The TXT
SHA-256 was `d94687610fbb963c608a24173c85f93c768f93ee4413afa8d9acbaf4ed0a4e63`.
Direct shell download from the VBPL host failed at DNS resolution, so this
result measures rendered-text alignment for one document.

The proposed acquisition workflow takes `(id, law_id)` from the corpus, uses
`law_id` for discovery, and checks the exact document identifier and version
before accepting a source. Check the document number and issue date in the
source header before trimming it. The derived TXT starts at the document-type
line after the issue date and keeps the title, preamble, and body through the
final article, including tables and formulas within articles. Stop at the
closing distribution or signature block, or at the appendix if it follows
the last article directly. Keep the accepted URL, retrieval date, source hash,
and match statuses with any derived title metadata. Apply the existing strict
heading count and body matching to the extracted text, and flag count
mismatches and ambiguous mappings for review.

`scripts/crawl_legal_document.py` exports one source at a time. Pass an
exact corpus `id` and either `--url` for a full-text HTML page that allows
automated access or `--html` for a saved UTF-8 HTML copy. The parser requires
a visible document number, date, type and title, preamble, article heading,
and closing block. It writes `data/laws/<id>.txt` and prints the source hash,
read time, issue date, and heading count. An existing output file is kept.

```bash
python scripts/crawl_legal_document.py 0 --url 'https://vbpl.vn/TW/Pages/vbpq-toanvan.aspx?ItemID=156738'
python scripts/fill_article_titles.py 0 --source-dir data/laws --dry-run
```

The VBPL URL returned HTTP 403 to a direct shell request in the development
environment on 2026-12-02. The `--html` path was exercised using an HTML
fixture wrapping the rendered official text from the earlier pilot. The
export passed the downstream count check and reproduced ten exact and two
approximate matches for `id=0`.

### Batch export from a published VBPL snapshot

The batch command reads the `metadata` and `content` Parquet files from
Thịnh Ngô's [Vietnamese Legal Documents snapshot](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents)
(CC BY 4.0), pinned to `8977887f17be2defae4c5171d55562e1cde7d695`.
Place `metadata.parquet` and `content.parquet` from that revision's `data/`
directory in `data/cache/vbpl/`. The measured file hashes are
`d7278e8b911a3a37bde871e24f4061f5beed651bb5f4ee177e2504f0633903fa`
and `69c5b99c7e22bd14075ebc60e8d216e9eb35c4f1ab28bfc4c0bc38a87de45aab`,
respectively.

```bash
python scripts/crawl_legal_documents.py --start-id 101
```

The default end ID is `2156`. The command joins the corpus `law_id` with
the snapshot's `so_ky_hieu` after NFC, case and whitespace normalization, then
joins the chosen source ID to its HTML. It ignores translation records. For
multiple candidates, identical trimmed texts count as one version. A distinct
version is selected when it alone matches every corpus body exactly and has
the same heading count. Other unresolved versions are reported as ambiguous.
Some snapshot rows already start at the document type and end at the final
article. These rows use the matched snapshot metadata to establish identity.
A visible document number that differs from the joined metadata causes the
source to be rejected.

The batch writes `data/laws/<id>.txt` and `data/stats/vbpl-report.json`.
The report distinguishes complete exact matches, complete matches with
approximate alignment, heading-count mismatches, incomplete body matches,
and unavailable or ambiguous sources. It records the snapshot ID, issue date,
and source-text hash for each exported document, along with the corpus hash
for the full run. The existing heading-count check
and body matching determine alignment status. TXT files are published
atomically and prior outputs are checked for equality. The formatted corpus
and manually collected files under `data/laws/` are preserved.

The first measured run over `id=101..2156` on 2026-12-02 found 2,055
nonempty corpus documents and wrote 1,629 TXT files. Of those exports, 408
matched all corpus articles exactly, another 627 matched all with the existing
approximate pass, 406 had unresolved body matches, and 188 had unequal
heading counts. The remaining records comprise 217 missing document numbers,
140 unusable sources, 69 ambiguous sources, and one empty corpus document.

The optional `--include-archive` retries documents for which the current
snapshot could not supply a usable, unambiguous text. It uses `legacy/metadata.parquet`
and `legacy/content.parquet` from the same release revision, saved locally as
`data/cache/vbpl/legacy-metadata.parquet` and `data/cache/vbpl/legacy-content.parquet`.
Their measured SHA-256 hashes are
`ca43df8977e66e029b8106163e00f3567376ee5cd4ad19ad0e6e048de48c95f5`
and `04c6db20f8d8e416e298b09f246b7ce947f85547038a0948835615e4ef8753c0`,
respectively.

```bash
python scripts/crawl_legal_documents.py --start-id 101 --include-archive
```

The report identifies exports from `legacy_content` and keeps an audit of failed
archive attempts. The measured run with the archive on 2026-12-02 exported
281 additional texts, for 1,910 TXT files across the same 2,056 documents.
Of these, 548 matched every article exactly and 655 matched every article with
the approximate pass. Another 226 had unequal heading counts and 481 had
unresolved body matches. There were 145 nonempty documents without an export
(73 missing from the current metadata, 41 ambiguous in the current snapshot,
and 31 with unusable current sources, all with unsuccessful archive attempts)
and one empty document.

The raw corpus labels `id=639` as `/2024/QH15`. Its 135 records map in order
to the [28 May 2023 draft Law on Social Insurance](https://cdn.thuvienphapluat.vn/uploads/tintuc/2023/06/01/03%20D%E1%BB%B1%20th%E1%BA%A3o%20Lu%E1%BA%ADt%20BHXH%20%28s%E1%BB%ADa%20%C4%91%E1%BB%95i%29.docx).
After NFC normalization, case folding, and removal of non-alphanumeric
characters, 133 paired article bodies match exactly. The remaining two
(`aid=17709`, `aid=17720`) differ by three characters in total. The draft puts
transitional provisions in Article 133 and the proposed effective date of
1 January 2025 in Article 135. The 1 March 2023 draft published on the
government portal has 133 articles and uses an 80-year age threshold for
social retirement benefits, compared with 75 in the matched May draft.
See the [March draft](https://xaydungchinhsach.chinhphu.vn/toan-van-du-thao-luat-bao-hiem-xa-hoi-sua-doi-119230317095523224.htm).
The extracted May draft is in `data/laws/639.txt`, with the source hashes
and article matches in `data/stats/metadata_verification.json`.
Both derived exports identify this revision with the local key
`DT-LUAT-BHXH-2023-05-28`. The raw key is `/2024/QH15`, reflecting a blank
number field in the draft. The mapping keeps all 135 article IDs and the
document ID. Ground-truth labels continue to resolve by `aid`. This local
key identifies a draft revision and carries no official document number.
The measured check found one training query that references the draft and
confirmed that all 2,505 distinct training reference IDs still resolve.

### Internal article structure

The raw schema is structured only to `document -> article`. Each
`content_Article` is a flat string containing the supplied article text. When
present, numbered clauses (Khoản) and lettered points (Điểm) remain embedded in
that string rather than appearing as nested fields. The article's own heading or
number is generally not included as a separate field, while occurrences such as
`Điều 11` inside the text usually denote cross-references.

A local comparison on 2026-12-01 found that `aid=1100` of `123/2021/NĐ-CP`
has identical 23,344-character bodies in the raw and formatted JSON files.
Its position-derived `article_number` is `14`. In `data/laws/39.txt`, the
record starts within the quoted Điều 57 in item 26 of the decree's Điều 1 and
ends at the introduction to item 35, before the decree's Điều 2. This is a
verified case of a corpus record containing a fragment of a top-level article.

A reproducible spot check on 2026-09-28 sampled 20 article IDs with Python
`random.Random(42)`: 16 contained heuristic numbered-clause markers and 9
contained heuristic lettered-point markers. Four short articles contained
neither. These regex counts are structural observations, not authoritative
Khoản/Điểm annotations; formatting varies and markers are frequently inline.

Consequently, fixed-token chunking may split a Khoản or Điểm. A future
structure-aware chunker must extract boundaries deterministically, retain
`chunk_id -> aid`, and keep extraction separate from article-level retrieval and
evaluation.

### Preliminary explicit-reference audit

A full-corpus deterministic audit on 2026-10-28 searched the 59,636 raw article
bodies for explicit `Điều N` references. It found 62,009 mentions across
18,181 articles. A conservative same-instrument pattern requiring forms such as
`Điều N của Luật này` or `Điều N Thông tư này` found 24,865 mentions across
12,609 articles. Treating the one-based position in a document's `content`
array as the provisional article number placed 23,205 mentions in range and
1,660 out of range. After deduplication, the in-range mentions represented
17,127 directed source/target aid pairs.

This audit does **not** establish that content position is an authoritative
article-number mapping. The supplied schema omits article numbers, and amendment
instruments can contain quoted/restarted numbering or only a subset of the
provisions they discuss. Of 1,513 laws containing a conservative local
reference, 1,363 had every detected target in range and 150 had at least one
out-of-range target. The latter must be marked ambiguous rather than silently
resolved. Even the internally consistent group remains `position_derived`
until checked against external titles or a human-review sample.

A second conservative pattern paired `Điều N` with an explicit nearby document
identifier such as `91/2017/NĐ-CP`. It found 4,614 mentions; 3,002 named a
`law_id` present in the supplied corpus and 2,807 also had an in-range
provisional article position. These yielded 2,229 unique cross-document edges.
Coordinated references and ranges such as `Điều 41, Điều 42` or `Điều 69 đến
Điều 74` are intentionally under-extracted by this preliminary pattern.

On the fixed 438-query development split, provisional outgoing local edges from
the fused top-five seeds recovered 18 gold aids missing from fused top 50 while
adding 0.71 distinct aids per query on average. Restricting sources to the 1,363
internally range-consistent laws still recovered 16 and added 0.69 per query.
Provisional cross-document edges recovered one additional missing gold at the
same seed depth. These are retrospective recall-gate diagnostics using
development labels, not measured retrieval results. They justify a reviewed,
disableable reference treatment but not deployment of unverified position
mapping.

The project owner manually checked the eight blank raw records against public
legal text on 2026-10-28. The five blank fourth positions in `919/QĐ-TTg`,
`01/QĐ-TTg`, `1261/QĐ-TTg`, `334/QĐ-TTg`, and `368/QĐ-TTg` are genuine Điều 4
execution provisions; the blank third position in `964/QĐ-TTg` is likewise a
genuine Điều 3. Their omitted bodies follow the standard form assigning
ministers, heads of agencies, provincial People's Committee chairs, and related
units responsibility for implementing the decision. These six aids therefore
retain valid article-number mappings but have `missing_body` status and must not
be silently populated without a separately sourced, provenance-bearing derived
text artifact.

`24-NQ/TW` is organized as numbered sections rather than legal articles, so its
blank final position (`aid=34344`) is not Điều 15 and the document must be
excluded only as a target of same-document position-derived Điều mapping. It
may still be a source of explicit references to article-numbered instruments;
those references are resolved against the target `law_id`, so the source's own
numbering scheme is irrelevant. `67/2023/NĐ-CP` has no Điều 79;
its blank final position (`aid=58295`) is a non-article trailing artifact, while
the preceding positions through Điều 78 remain unaffected. None of the eight
blank aids appears in the 2,190 training ground-truth lists. These facts are
manual owner verification, not an independently crawled repository artifact.

The deterministic v1 mapping records these exceptions in
`configs/reference_mapping_overrides.yaml`. `scripts/build_reference_graph.py`
produces an auditable article-number mapping, all extracted mention records,
and deduplicated resolved source/target edges. A nearby self-reference marker
such as `Thông tư này` takes precedence over a more distant external document
identifier in the same sentence; this prevents replacement or amendment prose
from assigning the local Điều mention to the wrong instrument. Missing-body
targets remain mapped for provenance but are marked ineligible for candidate
expansion. The extractor remains conservative: unresolved and ambiguous
mentions are retained for audit and are not graph edges.

The measured v1 build on 2026-10-28 produced 59,620 article mappings and
61,322 extracted mention records. Of these, 31,961 resolved to eligible corpus
targets, yielding 23,997 distinct eligible edges after source/target/scope
deduplication. Another 5,306 mentions named targets not represented by a valid
mapped article, 24,044 lacked a target instrument identifier, and 11 remained
ambiguous. These are extractor coverage counts, not retrieval effectiveness
results; the graph has not yet passed the fixed-split recall gate or a sampled
precision review.

A subsequent context audit on the same date showed that this first graph must
remain provisional. A deterministic random sample contained correct local and
explicit-ID edges, but also exposed a false local edge: `aid=50282` lists
`Điều 14` through `Điều 30 của Luật thú y` and later says `Thông tư này`; the
window-based extractor incorrectly attached Điều 19 to the source
`14/2016/TT-BNNPTNT` (`aid=50295`) instead of the named Veterinary Law
`79/2015/QH13` (`aid=16583`). The mention artifact now stores exact source
character offsets and surrounding context so repeated article numbers can be
audited without relocating the wrong occurrence. No v1 edge is accepted for a
retrieval treatment until target attribution is revised and sampled precision
is measured.

The same audit also disproved the assumption that a bare `Điều N` should always
resolve to the source law. Among the 24,044 currently unresolved mentions, a
context heuristic found 8,426 followed within 180 characters by a named
external instrument such as `Luật Đầu tư` or `Luật Thủy sản`; 1,832 had a
strong nearby self-reference marker within 80 characters. Another 7,789 had a
more distant self marker, often after a coordinated list, but this group also
contains amendment and quoted-heading constructions and cannot be accepted as
local without parsing the full reference span. The remaining records had a
preceding marker or no safely detected attribution. These categories are
diagnostic regex counts and may overlap legal constructions; they guide the v2
parser rather than constitute accepted annotations.

The precision-first v2 rebuild removed the backward-ID fallback and added
separate `named_target_without_law_id`, `amendment_target_without_law_id`, and
`quoted_article_heading` outcomes. It retains all 61,322 mention records but
accepts 30,603 mentions, representing 23,107 distinct structurally eligible
edges. It leaves 9,166 named-target mentions, 4,303 amendment targets, 1,155
quoted headings, 11,875 otherwise unattributed mentions, and 11 ambiguous
mentions out of the graph. Deterministic inspection confirmed that the known
Veterinary Law, nested amendment, later-unrelated-ID, and preceding-ID failure
cases no longer produce eligible edges. These counts supersede v1 for parser
development, but v2 still requires a recorded stratified precision sample and
fixed-split recall gate before use in retrieval.

The final pre-freeze audit on 2026-10-28 identified 1,408 compact integer-list
occurrences such as `Điều 65, 66, 67`; graph v2 resolved only the first numbered
article in those lists. Graph v3 deterministically expands comma- and
`và`-separated integer continuations after an explicit `Điều N`, while retaining
the same attribution, amendment, quotation, mapping, and eligibility guards.
It also excludes candidate-ineligible targets and 263 resolved self-reference
mentions from the retrieval edge artifact; all mentions remain available in
`reference_mentions.jsonl` for audit.

Graph v3 contains 71,640 mention records, 36,112 eligible resolved mentions,
and 25,404 distinct non-self eligible edges. A contextual inspection of the
first 30 new edges found ordinary coordinated legal citations with correctly
inherited same-document or explicit-law-ID scope. This is an assistant audit,
not independent legal annotation. On the retuned Harrier +
multilingual-E5-large first-stage artifact, v3 expanded two additional
same-document queries and one additional cross-document query but recovered no
additional gold over v2 in the retrospective fixed-budget gate. The parser
change was therefore accepted for deterministic coverage rather than selected
from a development gain.

Known fail-closed omissions remain: 1,219 occurrences of alphanumeric article
identifiers such as `Điều 8a` or `Điều 148đ` cannot be mapped safely by the
integer position-derived index; named instruments without an exact `law_id`,
ambiguous amendment targets, quoted replacement headings, missing targets, and
unsupported numbering schemes remain non-eligible. These records must not be
guessed into graph edges. Cross-document edges remain available for separate
analysis but are not enabled in the primary reference treatment.

The 5,306 `target_not_in_corpus` mentions require a finer distinction. There
were 2,231 cross-document mentions naming 630 distinct normalized `law_id`
values absent from the supplied corpus. Another 266 cross-document mentions
named a law present in the corpus but an unmapped article number, and 2,809
same-document mentions pointed outside that instrument's mapped article range.
The separate 24,044 `missing_target_law_id` records are not evidence that the
named law is absent: the extractor saw `Điều N` but could not conservatively
identify any target instrument from the nearby text.

The implemented generic chunk record preserves `chunk_id`, `aid`, `law_id`,
chunk index/type, encoding text, raw character offsets, token count, parse
status, structure path, and one or more source spans. Fixed tokenizer windows
have one exact source span satisfying
`original_text[char_start:char_end] == chunk_text`. Future composed
representations such as Khoản lead-in plus Điểm text must use multiple
`source_spans` rather than claiming one contiguous raw interval.

### Temporary chunk-granularity audit

On 2026-09-28, a temporary full-corpus audit compared article, heuristic Khoản,
and heuristic Điểm granularity. Điểm representations were formed as `Khoản
lead-in + Điểm text`, and every row retained `document_id`, `law_id`, `aid`, and
`article_position`. Length was approximated by `len(encoding_text.split())`;
these are whitespace-delimited word counts, not BGE-M3 tokenizer counts.

| Granularity | Chunks | Mean words | Chunks over 1,024 words | Aids with an over-limit chunk | Maximum words |
|---|---:|---:|---:|---:|---:|
| Article | 59,636 | 303.24 | 2,035 | 2,035 | 55,097 |
| Khoản | 207,012 | 86.53 | 479 | 384 | 12,403 |
| Điểm + Khoản lead-in | 349,904 | 61.74 | 167 | 108 | 9,440 |

All three temporary outputs covered all 59,636 aids, had unique chunk IDs, and
passed exact `original_text[char_start:char_end] == chunk_text` checks. The
heuristic parser found no Khoản boundary for 8,909 articles and therefore kept
those as article-level fallbacks. At point granularity, 148,339 chunks were
Khoản fallbacks because their Khoản had no detected Điểm.

The audit demonstrates that legal-structure splitting greatly reduces but does
not eliminate over-limit text. Any production chunker still needs a tokenizer-
window fallback for oversized Điểm, Khoản, unstructured articles, tables, or
appendices. The temporary files are under `/tmp/drill_chunk_analysis/` and are
not reproducibility artifacts; these measurements must be rerun with the actual
model tokenizer before reporting model-specific truncation rates.

### Fifty-document formatting audit

A deterministic `random.Random(42)` sample of 50 document rows contained 1,622
articles. A conservative heuristic recognized Khoản only at the article start or
after a blank-line separator, and Điểm only in list-like contexts within the
text. Results were:

- 1,427/1,622 articles (88.0%) had at least one conservative Khoản marker;
- 1,304/1,622 (80.4%) began with `1.` or `1)`;
- 758/1,622 (46.7%) had at least one contextual Điểm marker;
- all 50 documents contained some articles with Khoản markers, and 47/50
  contained some articles with Điểm markers;
- among articles with detected Khoản, 1,386/1,427 (97.1%) had a complete
  detected `1..n` sequence under the conservative parser;
- 28 articles longer than 200 whitespace-delimited words had no conservative
  Khoản boundary.

The 41 apparent non-sequential cases were frequently formatting misses rather
than genuinely missing legal clauses: examples contained glued text such as
`...2023.2.` or `2.Phát hành`, so a whitespace-dependent regex detected `1` and
`3` but missed `2`. Other exceptions included appendix/manual-style decimal
sections such as `4.1`, `4.2`, administrative tails, tables, and articles with an
unnumbered lead-in. Decimal-like patterns are also ambiguous with dates,
percentages, legal references, and document numbers.

The resulting parser rule should therefore be hierarchical and conservative:

1. take article boundaries from the supplied schema, never regex;
2. detect candidate Khoản markers using position and punctuation, then validate
   local numeric sequence rather than treating every number as a Khoản;
3. detect Điểm only inside the resolved Khoản span, using list context and the
   Vietnamese label sequence `a, b, c, d, đ, e, ...`;
4. preserve unnumbered lead-ins as context;
5. recognize decimal appendix sections separately from legal Khoản;
6. retain ambiguous text and fall back to tokenizer windows instead of forcing
   a structural annotation.

These figures measure formatting regularity under heuristics, not legal-boundary
precision or recall. A manually reviewed boundary sample is still required
before treating the parser as a research component.

A second `random.Random(43)` sample selected 50 documents after excluding all
document IDs from the first sample. It contained 1,498 articles and had zero
document overlap. The same conservative heuristic found:

- 1,362/1,498 articles (90.9%) with Khoản markers;
- 1,259/1,498 (84.0%) beginning with `1.` or `1)`;
- 692/1,498 (46.2%) with contextual Điểm markers;
- 1,299/1,362 detected Khoản sequences (95.4%) equal to global `1..n`;
- one article longer than 200 whitespace-delimited words without a conservative
  Khoản boundary;
- 49/50 documents with some Khoản markers and 49/50 with some Điểm markers.

Across the two disjoint samples (100 documents, 3,120 articles), 2,789 articles
(89.4%) had conservative Khoản markers, 2,563 (82.1%) began with `1.`/`1)`, and
1,450 (46.5%) had contextual Điểm markers. Of articles with detected Khoản,
2,685/2,789 (96.3%) matched a single global `1..n` sequence. In total, 99/100
documents had some detected Khoản structure and 96/100 had some detected Điểm
structure.

The second sample exposed a further exception: amending instruments embed quoted
provisions with their own Điều/Khoản/Điểm numbering. A flattened article can
therefore contain valid nested sequences such as `1, 2, 2, 3, ...`, or a quoted
replacement article followed by the next outer amendment item. Duplicate or
restarted numbering in these cases is not a formatting error. The parser must
not require one global sequence across the complete string; it should preserve
quotation/amendment spans where deterministically detectable, or mark the case
ambiguous and use a non-structural fallback. Other confirmed exceptions were
glued markers, unnumbered lead-ins, tables, administrative tails, and provisions
whose numbering begins above one.

### Production Khoản parser v1 audit

The first production parser, `conservative_line_sequence_v1`, was audited over
all 59,628 non-blank articles on 2026-09-29. It recognizes small positive
integer markers at the article start or a physical line start, requires a space
after `.` or `)`, and accepts only locally consecutive sequences of at least two
markers. Sequences may begin above one. Gaps, duplicates, and restarts are
marked ambiguous; decimal headings and glued markers are not forced into
structure.

| Parse status | Articles | Rate | Retrieval behavior |
|---|---:|---:|---|
| `parsed` | 47,959 | 80.43% | contiguous Khoản spans |
| `no_structure` | 10,066 | 16.88% | article token-window fallback |
| `ambiguous_sequence` | 1,603 | 2.69% | article token-window fallback |

A deterministic seed-42 review artifact sampled 30 articles per status under
`results/khoan_parser_audit_seed42/`. Preliminary inspection of the 30 `parsed`
examples found plausible numbered-clause boundaries. The ambiguous sample
confirmed both intended nested-amendment/restarted numbering and formatting
misses such as glued `2.` markers, while the no-structure sample included
legitimate unnumbered articles. The review template retains explicit
`boundary_correct`, `failure_type`, and `notes` fields; a completed human review
is still required before making a parser-accuracy claim. These coverage values
are measured parser behavior, not boundary precision or recall.

An independent seed-44 audit then selected 50 distinct `law_id` values and
reviewed all 1,675 non-blank articles belonging to them, rather than sampling
individual articles. It produced 1,347 `parsed` (80.42%), 294 `no_structure`
(17.55%), and 34 `ambiguous_sequence` (2.03%) articles. Concatenating every
accepted span reconstructed its source article exactly (0/1,347 coverage
failures). The observed exception types were already known: glued outer markers
such as `...2023.2.`, isolated single Khoản, and amendment text containing
nested or restarted numbering. No new failure category was found. Because both
fallback statuses retain the complete article through token-window chunking,
this is sufficient to use parser v1 for the controlled Khoản-chunking
experiment. It does not establish parser boundary accuracy; that would still
require completed human labels. The ignored review artifact is stored under
`results/khoan_parser_audit_50laws_seed44/`.

A second production audit used seed 45 to select 50 additional `law_id` values
after explicitly excluding all 50 seed-44 laws. Its 1,583 non-blank articles
contained 1,280 `parsed` (80.86%), 270 `no_structure` (17.06%), and 33
`ambiguous_sequence` (2.08%) cases, with zero accepted-span reconstruction
failures. The exceptions remained glued or malformed markers, sequences
starting above one, and nested amendment numbering; no new failure category was
observed. The ignored artifact is under
`results/khoan_parser_audit_50laws_seed45_disjoint/`.

### Production Điểm parser v1 audit

`conservative_vietnamese_letter_sequence_v1` detects `a)`, `b)`, ... markers
only inside accepted Khoản spans and only at a span start or after a line, tab,
colon, or semicolon separator. It follows the Vietnamese legal sequence
`a, b, c, d, đ, e, g, ...`, requires at least two consecutive markers, and
marks gaps, duplicates, or restarts ambiguous. This rejects incidental
parenthetical letters and treats nested amendment lists conservatively.

### Khoản–Điểm design audit

A deterministic seed-46 design audit selected 60 additional `law_id` values
after excluding all 100 laws from the seed-44 and seed-45 audits. It inspected
all 2,448 non-blank articles belonging to those laws with the BAAI/bge-m3 fast
tokenizer, a 512-token single-sequence ceiling, and the existing conservative
Khoản and Điểm parsers. This is a measured design audit, not a retrieval result.

The sample contained 1,966 Khoản-parsed articles and 482 article-level
fallbacks (425 `no_structure`, 57 `ambiguous_sequence`). Across 7,426 accepted
Khoản spans, 7,293 (98.21%) already fit within 512 tokens and therefore require
no structural split. Only 133 Khoản exceeded the budget: 116 had a valid Điểm
sequence, 14 had an ambiguous sequence, and 3 had no accepted Điểm structure.
The latter 17 retain the complete Khoản through token-window fallback.

For the 116 oversized, Điểm-parsed Khoản, greedy packing of consecutive whole
Điểm produced 241 packs containing 684 non-oversized Điểm; 104 of the 116
Khoản benefited from packing rather than emitting every Điểm separately. Pack
sizes ranged from one to eighteen Điểm. A further 26 individual Điểm exceeded
the remaining budget after their Khoản lead-in and require Điểm-local windows.
No sampled lead-in exhausted the 512-token budget, but this remains a required
fallback because it is possible by construction. Most oversized individual
Điểm in this sample came from `38/2015/TT-BTC` and contained nested forms such
as `a.1`, `b.1.1`, and longer administrative procedures.

Inspection of all 45 ambiguous Điểm sequences in the 60-law sample found the
already known conservative-parser cases: skipped or glued outer markers,
restarted lists in amendment text, nested lists, and Roman-list text that can
resemble repeated `i)` markers. No new data-loss path was found because every
unaccepted sequence falls back to a complete Khoản window. The ignored audit
artifacts are stored under
`results/khoan_diem_design_audit_60laws_seed46/`.

The design audit was then expanded to all 59,628 non-blank articles on
2026-09-30. Those articles represented 2,156 non-blank `law_id` groups and
contained 183,633 accepted Khoản spans. Exact BGE-M3 tokenization found that
181,424 Khoản (98.80%) fit the 512-token ceiling unchanged; only 2,209 (1.20%)
were oversized. Of the oversized Khoản, 1,867 had a valid Điểm sequence, 237
were ambiguous, and 105 had no accepted Điểm sequence. The 342 unaccepted
cases therefore require complete-Khoản token-window fallback.

Within the 1,867 oversized parsed Khoản, greedy packing helped 1,704 cases and
formed 3,964 packs from 12,484 non-oversized Điểm, instead of emitting one
representation per Điểm. Pack sizes ranged from one to eighteen complete Điểm.
A further 282 individual Điểm exceeded the remaining budget after repeating
their Khoản lead-in and require Điểm-local windows. Five Khoản had lead-ins
that consumed the usable budget and require complete-Khoản fallback. These five
measured cases validate retaining the lead-in-exhaustion guard even though it
did not occur in the 60-law sample.

The full-corpus artifact is stored under
`results/khoan_diem_design_audit_full/budget_audit.json`. The tokenizer warning
for source sequences longer than its advertised model length is expected in
this audit: it counts raw source tokens without model inference, and the
proposed chunker windows those sequences before encoding.

The implemented `KhoanDiemChunker` full-corpus smoke test reproduced these
branch counts and emitted 203,435 representations. Oversized individual Điểm
required 663 windows; the 342 unaccepted oversized Khoản plus five exhausted
lead-ins produced 347 complete-Khoản fallback groups. Every one of the 59,628
input `aid` values retained at least one representation, the observed maximum
encoded length was exactly 512 tokens, and the maximum was 153 representations
for one article. These are measured preprocessing facts, not retrieval metrics.

On the disjoint seed-45 sample, the 1,280 accepted articles contained 4,568
Khoản spans. The Điểm parser classified 893 Khoản as `parsed`, 3,664 as
`no_structure`, and 11 as `ambiguous_sequence`, producing 3,388 Điểm
representations before tokenizer-window fallback. Inspection of all 11
ambiguous cases found nested amendment lists, Roman sublists, or duplicated
letters (including likely `d`/`đ` source errors), rather than a new safe global
sequence rule. The ignored artifact is under
`results/diem_parser_audit_50laws_seed45_disjoint/`. These are parser coverage
counts, not manually labelled boundary precision or recall.

## Query dataset

The current Kaggle training path is:

```text
/kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet
```

```text
qid: int
question: str
relevant_laws: list[int]
```

Despite its name, `relevant_laws` contains ground-truth article IDs (`aid`). The
inspected training Parquet file uses `qid`, matching the official paper and the
submission schema.

The task website example supplied to this project uses `id`, while both the
official shared-task paper and the inspected file use `qid`. Treat the actual
Parquet schema as authoritative. The loader accepts either spelling for
portability, normalizes it to `qid` internally, and rejects rows containing both
with conflicting values. A normal retrieval result maps the query identifier to
a ranked list of `aid` values.

An article is relevant when the legal question can be answered Yes/No and that
answer is entailed by the meaning of the article. Relevance is therefore based
on answer-bearing legal entailment, not merely topical similarity.

## Preprocessing requirements

- Never modify original raw Parquet files in place.
- Make preprocessing deterministic.
- Preserve `aid` without lossy conversion or renumbering.
- Verify uniqueness assumptions explicitly rather than silently relying on them.
- Persist split IDs and reuse them across methods.
- Verify that every input query ID is preserved exactly once in predictions and
  submissions.

For every derived dataset, document its source/version, transformation and
filtering, random seed if applicable, output schema, and creation command or
configuration.

Raw data, derived corpora, checkpoints, and embeddings are local artifacts and
must not be committed unless explicitly requested and appropriately reviewed.

### Text-processing stages

Text processing is configured per retrieval branch rather than applied
destructively to the raw Parquet files. The intended order before sparse
indexing is:

```text
raw field selection -> Unicode/control/whitespace normalization
                    -> optional Vietnamese word segmentation
                    -> term tokenization -> optional term filtering
```

`configs/bm25.yaml` exposes each stage. The reproducible default remains NFKC,
lowercase, whitespace/control normalization, and Unicode regex-word tokens so
that new runs remain comparable with the recorded BM25 baseline. Vietnamese
diacritics, numbers, and stopwords are retained: accents and provision numbers
carry legal meaning, while an undocumented generic stopword list can remove
useful modality or negation terms.

The maintained optional Vietnamese segmenters are PyVi and VnCoreNLP. They are
experimental treatments, not interchangeable normalization. VnCoreNLP
additionally requires an explicit local JAR path. The segmenter name,
dependency/model version, and configuration must be preserved with the resolved
experiment configuration. With no word segmenter, the dependency-light Unicode
regex-word baseline is used. Earlier Underthesea and character/whitespace modes
were removed after the initial ablation to keep the active matrix focused.

One built-in `vi_legal_conservative` stopword preset is available for controlled
BM25 ablation. It retains legal modality, condition, temporal, threshold, and
reference terms and is disabled by default. Multi-syllable entries containing
underscores only match a segmenter that emits the same compound token, so
comparisons must hold the segmenter fixed. The broader legacy list and arbitrary
inline/file lists were removed because they increased configuration surface and
could silently delete consequential legal terms.

BM25 also supports vocabulary pruning by article-level document frequency.
`min_document_frequency` removes terms found in too few indexed articles;
`max_document_frequency` and `max_document_frequency_ratio` remove terms found
in too many. This is corpus-derived stopword/noise filtering, not raw collection
term-frequency filtering. BM25 already downweights common terms through IDF, so
the defaults (`1`, null, and `1.0`) disable pruning. When enabled, scoring and
document-length normalization both use the retained vocabulary, and run
metadata records original, retained, and pruned vocabulary sizes.

The legacy VnCoreNLP Python wrapper sends text to its Java process through a
local HTTP form whose request size is bounded. Before segmentation only, the
adapter therefore divides oversized text at whitespace into requests of at most
`segmenter_max_characters` (20,000 by default) and concatenates the resulting
terms. This prevents long legal appendices from causing HTTP 400 errors. It is
transport batching, not retrieval chunking: BM25 still indexes one document per
`aid` and document length/statistics are computed from the combined terms.

Dense encoders do not reuse the BM25 term tokenizer. E5/BGE/GTE inputs should
normally retain natural Vietnamese text and use the tokenizer shipped with the
pinned model checkpoint. Chunk boundaries and token budgets are a separate
preprocessing stage: the model tokenizer truncates an oversized input but does
not automatically create multiple searchable chunks.

## Verified local snapshot

The files inspected on 2026-09-28 contain:

- 2,157 legal documents and 59,636 articles;
- unique, contiguous document IDs `0..2156` and article IDs `0..59635`;
- 2,157 distinct non-null, non-blank `law_id` values, with no duplicates in this
  snapshot;
- 2,190 labeled queries with unique, non-contiguous `qid` values;
- 2,939 label entries covering 2,505 unique articles;
- no ground-truth article IDs missing from the corpus.

Known anomalies are one empty document, eight blank article texts, and three
queries whose `relevant_laws` contain duplicate IDs. The loader deduplicates gold
IDs while preserving first occurrence. Blank articles are reported by validation
and excluded from text indexes; none of the eight blank articles is a training
gold label.

Article lengths are highly skewed: median 835 characters, 99th percentile 8,835,
and maximum 255,092. Dense encoders and cross-encoders must therefore record and
test truncation or chunking behavior rather than relying on implicit tokenizer
defaults.

### Multilingual-E5-base token-length audit

Measured on Kaggle on 2026-09-29 with the tokenizer for
`intfloat/multilingual-e5-base` (un-pinned default revision). Lengths include the
configured E5 prefixes and model special tokens: two document-prefix tokens plus
two special tokens for articles, and three query-prefix tokens plus two special
tokens for queries. The audit covered 59,628 non-blank articles and all 2,190
training queries.

| Collection | Median | P90 | P95 | P99 | Maximum | Over 512 | Over 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Articles | 213 | 695 | 983.65 | 2,263.19 | 68,385 | 10,156 (17.03%) | 2,750 (4.61%) |
| Queries | 25 | 36 | 40 | 49.11 | 58 | 0 | 0 |

Thus 49,472 articles (82.97%) fit within 512 total tokens, 7,406 (12.42%)
fall in the 513--1,024 range, and 2,750 (4.61%) exceed 1,024. These are corpus
coverage figures, not evidence-loss rates: a separate gold-aid audit is needed
to determine how often answer-bearing text is truncated. The 1,024 threshold is
diagnostic only for this E5 audit; it does not establish that
`multilingual-e5-base` supports a 1,024-token input. BGE-M3 or another long-input
model must be audited with its own tokenizer and revision.

## Official split and evidence-set statistics

The organizer reports 2,190 labeled training queries, 312 public-test queries,
and 627 private-test queries. The average number of relevant articles is 1.34,
1.31, and 1.32 respectively; the corresponding maxima are 9, 4, and 5. These
published values confirm that DRiLL is a variable-size evidence-set retrieval
task rather than a top-1 classification task.

The organizer also groups queries into five legal domains: Economics and
Finance (EF), State Management and Law (SL), Society, Culture and Education
(SCE), Infrastructure and Development (ID), and Science and Technology (ST).
Reported totals are 1,048, 1,052, 379, 431, and 219 queries respectively. The
current Parquet files do not include a domain column or an official query-to-
domain mapping. Domain-wise evaluation must therefore remain disabled until a
reproducible mapping is obtained; inferred domain labels must not be presented
as organizer annotations.

Source: Vuong et al., DRiLL Shared Task 2025 overview and its extended journal
version, linked from `docs/competition_review.md`.


## Verified presentation example (2026-11-05)

A direct read of local `data/dataset/parquet/train.parquet` confirmed query `qid=730`,
“Viên chức có được tạm hoãn nghĩa vụ quân sự không?”, with relevance labels
`[55075, 4993]`. The local corpus maps aid 55075 to law_id `78/2015/QH13`
and aid 4993 to `48/2019/QH14`. This verifies dataset labels/identifier mappings,
not a new legal interpretation or the system's prediction on that query.
The problem-statement slide displays these as expected output/evaluation gold;
they must not appear as inference inputs.
