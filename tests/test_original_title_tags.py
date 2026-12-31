"""Publication regressions with local language detection and an offline model stub."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from review_engine import title_hook_ai as titles


class OriginalTitleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name) / 'job'
        self.output = Path(directory.name) / 'output'
        self.data = Path(directory.name) / 'data'
        self.llm = Mock()
        self.title = 'Part 2: «Qui va survivre à cette étrange épreuve»？ #Survie'

    def save(self, title, **options):
        return titles.save_publish_copy_pack(title, self.output / 'video', job_dir=self.job,
                                             data_dir=self.data, output_root=self.output, **options)

    def test_french_source_survives_english_story_and_vietnamese_account(self):
        self.llm.ask_json.return_value = {
            'best_title': 'Chưa từng thấy cá voi, bạn có chọn đúng sân ga?',
            'hashtags': ['#survie', '#baleine', '#Épreuve', '#épreuve', '#défi'],
        }
        pack = titles.generate_viral_post_pack(
            self.llm, self.job, self.title, 'The explosion', 'A taxi and a promise', 'Vietnamese',
            custom_title_prompt='Rewrite as a question', prev_titles=[self.title],
        )
        system, user = self.llm.ask_json.call_args.args
        self.assertIn('Write all hashtags in French', system)
        self.assertNotIn('Rewrite as a question', system + user)
        self.assertEqual(json.loads(user)['source_title'], self.title)
        self.assertEqual(pack['title'], self.title)
        self.assertEqual(pack['hashtags'], ['#baleine', '#Épreuve', '#défi'])
        self.assertEqual(pack['tiktok_caption'], self.title + ' #baleine #Épreuve #défi')
        self.assertEqual(titles.load_sidecar_pack(self.job), pack)
        saved = self.save(self.title)
        self.assertEqual(saved['tiktok_caption'], pack['tiktok_caption'])
        self.assertIn(pack['tiktok_caption'], Path(saved['caption_txt_path']).read_text(encoding='utf-8'))
        history = titles.load_publish_history(output_root=self.output, data_dir=self.data)
        self.assertEqual(history[0]['title'], self.title)
        self.assertEqual(history[0]['tiktok_caption'], pack['tiktok_caption'])

    def test_french_audio_takes_precedence_over_a_localized_title(self):
        self.llm.ask_json.return_value = {'hashtags': '#équilibre #vérité #café'}
        title = 'The last day before the end of the world'
        pack = titles.generate_viral_post_pack(self.llm, self.job, title, source_language='fr-FR')
        self.assertIn('Write all hashtags in French', self.llm.ask_json.call_args.args[0])
        self.assertEqual(pack['tiktok_caption'], title + ' #équilibre #vérité #café')
        self.assertEqual(titles.resolve_title_language('condense', 'vi-VN', sample_text=self.title), 'French')
        self.assertEqual(titles.resolve_title_language('condense', 'de-DE', 'translate', self.title), 'German')

    def test_rejected_or_unavailable_tags_never_reuse_an_earlier_result(self):
        self.llm.ask_json.side_effect = [
            {'hashtags': ['#océan']}, TimeoutError(), None, {'best_title': 'Changed'},
            {'hashtags': [123, '#123', '#two words', '#bad/tag', '#' + 'a' * 29]},
            {'hashtags': ['#sinhTồn', '#thảmhọa']},
        ]
        first = titles.generate_viral_post_pack(self.llm, self.job, self.title)
        self.assertEqual(first['hashtags'], ['#océan'])
        self.assertEqual(self.save(self.title, hashtags=[])['tiktok_caption'], self.title)
        self.assertEqual(self.save('Another title')['hashtags'], [])
        for case in ('timeout', 'missing', 'wrong key', 'invalid tags', 'Vietnamese'):
            with self.subTest(case=case):
                pack = titles.generate_viral_post_pack(self.llm, self.job, self.title)
                self.assertEqual(pack, {'title': self.title, 'hashtags': [], 'tiktok_caption': self.title})
                self.assertEqual(titles.load_sidecar_pack(self.job), pack)
                self.assertEqual(self.save(self.title)['hashtags'], [])

    def test_vietnamese_audio_retains_the_title_alone(self):
        title = 'Nơi trú ẩn cuối cùng của những người sống sót'
        pack = titles.generate_viral_post_pack(self.llm, self.job, title, source_language='vi-VN')
        self.llm.ask_json.assert_not_called()
        self.assertEqual(pack, {'title': title, 'hashtags': [], 'tiktok_caption': title})

    def test_compound_french_tags_are_verified_without_changing_their_spelling(self):
        tags = ['#Survie', '#Bunker', '#FinDuMonde', '#ScienceFiction', '#Inondation']
        self.llm.ask_json.return_value = dict(language='fr', hashtags=tags)
        title = 'La fin du monde approche'
        pack = titles.generate_viral_post_pack(self.llm, self.job, title, source_language='fr')
        self.assertEqual(pack['tiktok_caption'], ' '.join([title, *tags]))

    def test_mismatched_and_unverified_tags_do_not_replace_french_caption(self):
        for answer in [
            dict(language='vi', hashtags=['#sinhTon']),
            dict(hashtags='#sinhtontanthe #trituesieupham #bianduongham #luachonsinhtu #thamhoangaplut'),
            dict(language='fr', hashtags='#sinhtontanthe #trituesieupham #bianduongham #luachonsinhtu #thamhoangaplut'),
            dict(language='fr', hashtags='#Story #Adventure #Train #Challenge #Disaster'),
        ]:
            with self.subTest(answer=answer):
                self.llm.ask_json.return_value = answer
                pack = titles.generate_viral_post_pack(self.llm, self.job, self.title, source_language='fr')
                self.assertEqual(pack['tiktok_caption'], self.title)
                self.assertEqual(pack['hashtags'], [])

    def test_cancellation_propagates(self):
        self.llm.ask_json.side_effect = InterruptedError()
        with self.assertRaises(InterruptedError):
            titles.generate_clickbait_title(self.llm, self.job, self.title, title_style='keep_original')
        self.assertFalse((self.job / 'publish_pack.json').exists())

    def test_history_backfill_never_invents_tags(self):
        folder = self.output / 'safe-name'
        folder.mkdir(parents=True)
        qa = {'selection_plan': {'title': self.title}}
        (folder / 'render_qa.json').write_text(json.dumps(qa), encoding='utf-8')
        entry, = titles.load_publish_history(output_root=self.output, data_dir=self.data)
        self.assertEqual(entry['hashtags'], [])
        self.assertEqual(entry['tiktok_caption'], self.title)
