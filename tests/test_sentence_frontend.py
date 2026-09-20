"""Public behavioral cases; no private snapshots or model dependencies."""
import unittest
import sentence_frontend as frontend
from sentence_stream import prepare_sentences


class FakeTokenizer:
    def split_sentences(self, tokens, max_tokens_per_sentence=120):
        return [tokens[i:i + max_tokens_per_sentence] for i in range(0, len(tokens), max_tokens_per_sentence)]

    def tokenize(self, text):
        return list(text)


class SentenceFrontendTests(unittest.TestCase):
    def test_punctuation_splitting_and_first_limit(self):
        self.assertEqual(frontend.split_phrases('你好，今天见。'), ['你好，', '今天见。'])
        self.assertEqual(frontend.split_phrases(''), [])
        self.assertEqual(frontend.split_phrases('你好！！！再见'), ['你好！', '再见,'])

    def test_generic_annotation_and_hotwords(self):
        self.assertEqual(frontend.replace_pinyin_annotations('请[读|du2][lu4][说明]'), '请du2lu4[说明]')
        self.assertEqual(frontend.hotwords_replace('读书', ['[读|du2]']), 'du2书')
        self.assertEqual(frontend.hotwords_replace('示例名字', ['示例名字']), "'示例名字'")

    def test_numbers_plates_and_greek(self):
        self.assertEqual(frontend.space_license_plates_in_text('京A12345'), '京 A 1 2 3 4 5')
        self.assertEqual(frontend.replace_greek_letters('α和β'), 'Alpha和Beta')
        pieces = frontend.split_phrases('3.14，2.5e-3。')
        self.assertEqual(pieces, ['3.14，', '2.5e-3。'])

    def test_prepare_pipeline(self):
        sentences = prepare_sentences(FakeTokenizer(), '你好，世界。')
        self.assertEqual([''.join(s) for s in sentences], ['你好，', '世界。'])
        self.assertEqual(prepare_sentences(FakeTokenizer(), ''), [])
        self.assertEqual(''.join(sum(prepare_sentences(FakeTokenizer(), '希腊α，车牌京A12345。'), [])), '希腊Alpha，车牌京 A 1 2 3 4 5。')

    def test_long_phrases_are_delegated_to_tokenizer(self):
        from unittest.mock import Mock
        tokenizer = FakeTokenizer()
        tokenizer.split_sentences = Mock(wraps=tokenizer.split_sentences)
        pieces = prepare_sentences(tokenizer, '长' * 360)
        tokenizer.split_sentences.assert_called_once()
        self.assertTrue(all(len(piece) <= 120 for piece in pieces))
