#!/usr/bin/env python3
"""Validate the v3 benchmark and fresh set against the current corpus.

Usage:
    python3 eval/fixes-2026-12-02/validate_questions.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = {row['chunk_id']: row for row in map(json.loads, (ROOT / 'dataset/chunks.jsonl').open(encoding='utf-8'))}
QUESTIONS = [json.loads(line) for line in (ROOT / 'eval/questions.v3.jsonl').open(encoding='utf-8')]
OLD = [json.loads(line) for line in (ROOT / 'eval/questions.v2.0.jsonl').open(encoding='utf-8')]
FRESH = [json.loads(line) for line in (ROOT / 'eval/fresh.v3.jsonl').open(encoding='utf-8')]
ALLOWED_LINK_PREFIXES = {'project', 'person', 'unit', 'partner'}


def check_rows(rows, label, require_fresh_split=False):
    errors = []
    qids = [row['qid'] for row in rows]
    if len(qids) != len(set(qids)):
        errors.append(f'{label}: duplicate qids')
    for row in rows:
        qid = row['qid']
        question = row['question']
        if not 8 <= len(question.split()) <= 30:
            errors.append(f'{qid}: question word count {len(question.split())}')
        if not question.endswith('?'):
            errors.append(f'{qid}: question does not end with ?')
        link = row.get('nextlab_link', '')
        if not link or ':' not in link or link.split(':', 1)[0] not in ALLOWED_LINK_PREFIXES:
            errors.append(f'{qid}: bad nextlab_link {link!r}')
        if row['answer'].lower() in question.lower():
            errors.append(f'{qid}: answer appears verbatim in question')
        if require_fresh_split and row.get('split') != 'fresh':
            errors.append(f'{qid}: fresh row has split {row.get("split")!r}')
        if not row['answerable'] and row['question_type'] == 'unanswerable':
            if row['gold_chunk_ids'] or row['gold_doc_ids'] or row['support_quotes']:
                errors.append(f'{qid}: unanswerable row has gold data')
            if not row.get('absence_check'):
                errors.append(f'{qid}: unanswerable row missing absence_check')
        for quote in row.get('support_quotes', []):
            chunk = CHUNKS.get(quote['chunk_id'])
            if chunk is None:
                errors.append(f'{qid}: missing support chunk {quote["chunk_id"]}')
            elif quote['quote'] not in chunk['text']:
                errors.append(f'{qid}: support quote not exact in {quote["chunk_id"]}')
        for chunk_id in row['gold_chunk_ids']:
            chunk = CHUNKS.get(chunk_id)
            if chunk is None:
                errors.append(f'{qid}: missing gold chunk {chunk_id}')
            elif chunk['doc_id'] not in row['gold_doc_ids']:
                errors.append(f'{qid}: doc mismatch for {chunk_id}')
        if row['question_type'] == 'multi_hop':
            docs = {CHUNKS[c]['doc_id'] for c in row['gold_chunk_ids'] if c in CHUNKS}
            if len(docs) < 2:
                errors.append(f'{qid}: multi_hop uses fewer than two documents')
    return errors


def main():
    errors = []
    errors += check_rows(QUESTIONS, 'questions.v3')
    errors += check_rows(FRESH, 'fresh.v3', require_fresh_split=True)

    if Counter(row['split'] for row in QUESTIONS) != {'dev': 70, 'test': 30}:
        errors.append('questions.v3: split balance is not 70 dev / 30 test')

    if [row['qid'] for row in QUESTIONS] != [row['qid'] for row in OLD]:
        errors.append('questions.v3: qid order changed from v2.0')
    for old, new in zip(OLD, QUESTIONS):
        if old['question_type'] != new['question_type']:
            errors.append(f'{new["qid"]}: question_type changed from {old["question_type"]}')
        if old['split'] != new['split']:
            errors.append(f'{new["qid"]}: split changed from {old["split"]}')

    test = [row for row in QUESTIONS if row['split'] == 'test']
    test_docs = {doc for row in test for doc in row['gold_doc_ids']}
    test_chunks = {chunk for row in test for chunk in row['gold_chunk_ids']}
    fresh_docs = {doc for row in FRESH for doc in row['gold_doc_ids']}
    fresh_chunks = {chunk for row in FRESH for chunk in row['gold_chunk_ids']}
    if fresh_docs & test_docs:
        errors.append(f'fresh.v3: test doc overlap {sorted(fresh_docs & test_docs)}')
    if fresh_chunks & test_chunks:
        errors.append(f'fresh.v3: test chunk overlap {sorted(fresh_chunks & test_chunks)}')

    test_questions = {row['question'].strip().lower() for row in test}
    for row in FRESH:
        if row['question'].strip().lower() in test_questions:
            errors.append(f'{row["qid"]}: exact question duplicate in test split')

    print(f'questions.v3: {len(QUESTIONS)} rows, {Counter(r["split"] for r in QUESTIONS)}')
    print(f'fresh.v3: {len(FRESH)} rows, {Counter(r["question_type"] for r in FRESH)}')
    print(f'links: {sum(1 for r in QUESTIONS + FRESH if r.get("nextlab_link"))}/{len(QUESTIONS) + len(FRESH)}')
    if errors:
        print(f'FAIL: {len(errors)} error(s)')
        for error in errors:
            print(f'  - {error}')
        return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
