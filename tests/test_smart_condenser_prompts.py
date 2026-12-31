"""Offline prompt and output timing checks for Smart Condenser."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from review_engine.pipeline import ReviewPipeline
from review_engine.smart_condenser import (
    CONDENSE_VARIANT_STRATEGIES,
    SmartCondensePlanner,
    _build_condense_variant_prompt_block,
)


class SmartCondenserPromptTest(unittest.TestCase):
    def test_review_receives_english_strategy_for_old_condense_history(self):
        strategy = CONDENSE_VARIANT_STRATEGIES[0]
        row = dict(angle='Smart Condense 50% — ' + strategy['name'], edit_strategy=strategy['name'],
                   title='Giữ tên gốc')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'variant_history.json').write_text(json.dumps([row]), encoding='utf-8')
            pipe = ReviewPipeline.__new__(ReviewPipeline)
            prepared = pipe._load_variant_history(path)[0]
            self.assertEqual(prepared['angle'], 'Smart Condense 50% — ' + strategy['key'])
            self.assertEqual(prepared['edit_strategy'], strategy['key'])
            self.assertEqual(prepared['title'], row['title'])
            self.assertEqual(pipe._load_variant_history(path, for_prompt=False), [row])

    def test_multi_clip_english_prompt_and_opening_hook_timing(self):
        llm = Mock()
        llm.ask_json.return_value = {
            'opening_hook': {'video': 'V1', 'hook_start': 20, 'hook_end': 25, 'summary': 'The reveal'},
            'picks': [
                {'video': f'V{i}', 'best_start': 0, 'best_end': 15, 'score': 9, 'summary': 'The search'}
                for i in (1, 2)
            ],
        }
        clips = [
            {'media': {'duration_sec': 30, 'title': f'Clip {i}', 'source_video': f'{i}.mp4'}}
            for i in (1, 2)
        ]
        with tempfile.TemporaryDirectory() as folder:
            plan = SmartCondensePlanner(llm).plan_multi_videos(
                folder, clips, {}, folder, {1: [{'start': 1, 'end': 2, 'text': 'Look here.'}]}, final_speed=1.25,
            )
            saved = json.loads((Path(folder) / 'condense_plan.json').read_text(encoding='utf-8'))

        llm.ask_json.assert_called_once()
        system, user = llm.ask_json.call_args.args
        self.assertIn('original audio', system)
        self.assertIn('opening_hook', system)
        self.assertIn('SOURCE VIDEOS', user)
        self.assertIn("dialogue='Look here.'", user)
        self.assertNotRegex(system + user, r'[ĐđĂăƠơƯưẠ-ỹ]')
        hook = plan.blocks[0]
        self.assertEqual((hook.role, hook.speed, hook.out_start, hook.out_end), ('hook_flash', 1.25, 0, 4))
        self.assertGreater(len(plan.blocks), 1)
        for previous, current in zip(plan.blocks, plan.blocks[1:]):
            self.assertEqual(previous.out_end, current.out_start)
            self.assertEqual(previous.block_index + 1, current.block_index)
        self.assertAlmostEqual(saved['actual_src_dur_sec'], sum(b.src_duration_sec for b in plan.blocks))
        self.assertEqual(saved['est_output_dur_sec'], plan.blocks[-1].out_end)

    def test_saved_localized_strategy_names_stay_out_of_prompts(self):
        for i, strategy in enumerate(CONDENSE_VARIANT_STRATEGIES, 1):
            with self.subTest(strategy=strategy['key']):
                history = [{'run_index': i, 'edit_strategy': strategy['name']}]
                _, prompt = _build_condense_variant_prompt_block(i + 1, history)
                self.assertIn(strategy['key'], prompt)
                self.assertNotIn(strategy['name'], prompt)
                self.assertNotRegex(prompt, r'[ĐđĂăƠơƯưẠ-ỹ]')
