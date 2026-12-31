"""Review mode stays local to its queue job, form and successful outputs."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import v2_pipeline_worker as worker
from core.bkt_db import BKTDatabase, DEFAULT_FRAME_SUB_CONFIG, merge_account_config
from review_engine import pipeline
from review_engine.review_features import CURRENT_MODE, analysis_enabled, review_scope


class ReviewRolloutTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pipe = pipeline.ReviewPipeline.__new__(pipeline.ReviewPipeline)
        self.pipe.cfg = {}

    def test_nested_and_concurrent_modes(self):
        token = CURRENT_MODE.set('documentary')
        self.addCleanup(CURRENT_MODE.reset, token)
        with ThreadPoolExecutor(max_workers=1) as other:
            with review_scope():
                with review_scope():
                    self.assertTrue(analysis_enabled('review'))
                    self.assertFalse(analysis_enabled('condense'))
                self.assertTrue(analysis_enabled())
                self.assertFalse(other.submit(analysis_enabled).result())
        self.assertEqual(CURRENT_MODE.get(), 'documentary')
        self.assertFalse(analysis_enabled())

    def test_review_entry_points_restore_mode_on_failure(self):
        seen = []
        def fail(*args, **kwargs):
            seen.append(analysis_enabled())
            raise InterruptedError()
        with patch.object(pipeline, 'load_form', side_effect=fail):
            for run, source in [(self.pipe.run_brain_only, 'a'), (self.pipe.run_full, 'b'),
                                (self.pipe.run_multi_source_full, ['a', 'b'])]:
                with self.assertRaises(InterruptedError):
                    run(source)
                self.assertFalse(analysis_enabled())
        self.assertEqual(seen, [True] * 3)

    def test_review_cache_isolated_and_replaced_source_is_new(self):
        sample = self.folder / 'sample.mp4'
        sample.write_bytes(b'first')
        with patch.object(pipeline, 'TEMP_DIR', self.folder):
            path = lambda: self.pipe.make_job_dir(str(sample), 'basic_preview_16x9')
            legacy = path()
            with review_scope():
                new = path()
                self.assertEqual(new.parent, self.folder / 'review_ai')
                sample.write_bytes(b'second')
                self.assertNotEqual(path(), new)
            self.assertEqual(legacy, path())
            self.assertEqual(legacy.parent, self.folder)

    def test_only_successful_cuts_enter_history_once(self):
        info = dict(planned_beats=[dict(narration='hello', planned_shots=[dict(covered_shot_ids=['S2', 'S3'])])])
        with review_scope():
            final = self.pipe._finished_review({}, info, 'Title', self.folder / 'run_01')
            for commit in (False, True, True):
                self.pipe.begin_queued_render()
                self.pipe._append_variant_history(self.folder, 1, {}, final)
                if commit:
                    self.pipe.finish_queued_render()
                self.pipe.abort_queued_render()
                rows = self.pipe._load_variant_history(self.folder)
                self.assertEqual(len(rows), int(commit))
            self.assertEqual(rows[0]['shot_ids'], ['S2', 'S3'])
            self.assertIsNone(self.pipe._pending_history)

    def test_failed_review_then_condense_same_worker(self):
        db = Mock()
        db.claim_next_pending_job.side_effect = [dict(id=i, account_id=i, source_url='local.mp4') for i in (1, 2)] + [None]
        db.get_account.side_effect = [dict(name='QA', config=dict(work_mode=mode, export_mode='mp4_only',
                                       review_angle='  khách quan  ')) for mode in ('review', 'condense')]
        seen = []
        def fail(**kw):
            seen.append((CURRENT_MODE.get(), analysis_enabled(), kw.get('angle_hint'), self.pipe._defer_history))
            raise ValueError('deliberate failure before rendering')
        self.pipe.run_full = self.pipe.run_condense_full = fail
        job = worker.V2PipelineWorker(db, {}, self.folder, auto_upload=False)
        with patch.object(pipeline, 'ReviewPipeline', return_value=self.pipe), patch.object(
                job, '_sync_runtime_ai_config', return_value='agy'), patch.object(
                worker, 'preflight_ai_route_for_job'), patch.object(worker.time, 'sleep'):
            job.run()
        self.assertEqual(seen, [('review', True, 'khách quan', True), ('condense', False, None, False)])
        self.assertFalse(analysis_enabled())


class FastChopSettingsTests(unittest.TestCase):
    def test_migrate_only_active_chop_settings_and_keep_future_saves_clean(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db = BKTDatabase(folder / 'queue.db')
        channel = db.upsert_channel('Chop')
        other = db.upsert_channel('Review', config=dict(frame_sub=dict(sub_enabled=True, sub_font_size=77)))
        a = db.upsert_channel('A')
        b = db.upsert_channel('B')
        group = db.save_channel_group('Shared', [a, b], base_channel_id=a)
        original = db.get_channel(other)['config_json']
        frame = dict(sub_enabled=True, sub_capcut_style='custom', sub_font_size=72, sub_capcut_animation='word',
                     bg_mode='style', part_header_bold=True, hsl=dict(red=dict(h=11)))
        legacy = dict(work_mode='fast_chop', frame_sub=frame, subtitle_mode='translate',
                      subtitles_before_fast_chop=True, trim_start_sec=9, custom_setting='preserve')
        with db._connect() as con:
            for table, key in [('source_channels', channel), ('channel_groups', group)]:
                con.execute(f"UPDATE {table} SET config_json=?, updated_at='original' WHERE id=?",
                            (json.dumps(legacy), key))
        db = BKTDatabase(db.db_path)
        expected = dict(work_mode='fast_chop', subtitle_mode='off', trim_start_sec=9, custom_setting='preserve',
                        frame_sub=dict(sub_enabled=False, bg_mode='style', part_header_bold=True, hsl=dict(red=dict(h=11))))
        for cid in (channel, a, b):
            self.assertEqual(json.loads(db.get_channel(cid)['config_json']), expected)
            self.assertNotIn('sub_font_size', db.get_channel(cid)['config']['frame_sub'])
        self.assertEqual(db.get_channel(other)['config_json'], original)
        with db._connect() as con:
            self.assertEqual(con.execute('SELECT updated_at FROM source_channels WHERE id=?', (channel,)).fetchone()[0], 'original')
            self.assertEqual(con.execute('SELECT updated_at FROM channel_groups WHERE id=?', (group,)).fetchone()[0], 'original')
            db._migrate_fast_chop_subtitles(con)
            self.assertEqual(con.total_changes, 0)
        db.upsert_channel('Chop', config=legacy, channel_id=channel)
        db.save_channel_collection(a, name='Shared', youtube_url='@a', notes='', config=legacy, extra_urls=['@b'])
        for cid in (channel, a):
            saved = json.loads(db.get_channel(cid)['config_json'])
            self.assertEqual(saved['subtitle_mode'], 'off')
            self.assertNotIn('subtitles_before_fast_chop', saved)
            self.assertEqual({k: v for k, v in saved['frame_sub'].items() if k.startswith('sub_')}, {'sub_enabled': False})
        self.assertTrue(legacy['frame_sub']['sub_enabled'])


class ReviewFormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import app_v2
        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def dialog(self, **options):
        with patch('core.voice_engine.list_capcut_voices', return_value=[dict(id='demo', name='Demo')]):
            dialog = self.gui.ChannelMotifDialog(dict(name='QA', config=merge_account_config(options)))
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.reject)
        return dialog

    def test_form_angle_only_on_review_and_persists(self):
        dialog = self.dialog(work_mode='review', review_angle='Kể như người trong cuộc', title_custom_prompt='Title')
        self.assertEqual(dialog.edt_review_angle.text(), 'Kể như người trong cuộc')
        for mode in ['condense', 'documentary', 'fast_chop', 'action_story', 'review']:
            dialog.cmb_mode.setCurrentIndex(dialog.cmb_mode.findData(mode))
            self.assertEqual(dialog._bx_angle.isHidden(), mode != 'review')
            self.assertEqual(dialog._bx_subm.isHidden(), mode != 'condense')
        dialog.edt_review_angle.setText('  Bất ngờ  ')
        dialog._on_save()
        saved = merge_account_config(dialog.cfg)
        self.assertEqual(saved['review_angle'], 'Bất ngờ')
        self.assertEqual(saved['title_custom_prompt'], 'Title')

    def test_legacy_translation_becomes_original_across_modes_and_studio_controls(self):
        dialog = self.dialog(work_mode='condense', subtitle_mode='translate', country_locale='vi-VN',
                             title_style='custom', title_custom_prompt='Rewrite',
                             frame_sub=dict(sub_enabled=True, part_header_text_color='#22AA00'))
        self.assertFalse(hasattr(dialog, 'cmb_title_style'))
        self.assertFalse(hasattr(dialog, 'edt_title_prompt'))
        sub = dialog.cmb_sub_mode
        self.assertEqual([sub.itemData(i) for i in range(sub.count())], ['original', 'off'])
        self.assertEqual(sub.currentData(), 'original')
        sub.setCurrentIndex(sub.findData('off'))
        self.assertFalse(dialog.chk_q_sub.isChecked())
        self.assertFalse(dialog.studio.chk_sub.isChecked())
        dialog.studio.chk_sub.click()
        self.assertEqual(sub.currentData(), 'original')
        self.assertTrue(dialog.chk_q_sub.isChecked())
        dialog.chk_q_sub.click()
        self.assertEqual(sub.currentData(), 'off')
        for mode in ('documentary', 'review', 'action_story', 'fast_chop', 'condense'):
            dialog.cmb_mode.setCurrentIndex(dialog.cmb_mode.findData(mode))
            self.assertFalse(dialog.studio.get_config()['sub_enabled'])
        sub.setCurrentIndex(sub.findData('original'))
        dialog._on_save()
        self.assertTrue(dialog.cfg['frame_sub']['sub_enabled'])
        self.assertEqual(dialog.cfg['subtitle_mode'], 'original')
        self.assertEqual(dialog.cfg['country_locale'], 'vi-VN')
        self.assertEqual(dialog.cfg['frame_sub']['part_header_text_color'], '#22AA00')

    def test_fast_chop_hides_captions_and_discards_styles_only_on_save(self):
        dialog = self.dialog(work_mode='review', frame_sub=dict(sub_enabled=True, sub_font_size=72))
        dialog.studio.ctrl_tabs.setCurrentIndex(dialog.studio._sub_tab)
        dialog.cmb_mode.setCurrentIndex(dialog.cmb_mode.findData('fast_chop'))
        self.assertTrue(dialog.chk_q_sub.isHidden())
        self.assertFalse(dialog.chk_q_sub.isEnabled())
        self.assertFalse(dialog.studio.ctrl_tabs.isTabVisible(dialog.studio._sub_tab))
        self.assertFalse(dialog.studio.chk_sub.isEnabled())
        self.assertFalse(dialog.studio.canvas.cfg['sub_enabled'])
        self.assertEqual(dialog.cmb_sub_mode.currentData(), 'off')
        self.assertNotIn('phụ đề', dialog.cmb_mode.currentText())
        self.assertNotIn('Sub', dialog.tabs.tabText(1))
        dialog.cmb_mode.setCurrentIndex(dialog.cmb_mode.findData('review'))
        self.assertTrue(dialog.studio.chk_sub.isChecked())
        self.assertEqual(dialog.studio.get_config()['sub_font_size'], 72)
        dialog.cmb_mode.setCurrentIndex(dialog.cmb_mode.findData('fast_chop'))
        dialog.chk_q_sub.click()
        dialog.studio.chk_sub.click()
        dialog.chk_q_title.click()
        dialog.edt_name.setText('New name')
        self.assertNotIn('Sub', dialog.studio.lbl_header.text())
        self.assertFalse(dialog.studio.get_config()['sub_enabled'])
        dialog._on_save()
        self.assertEqual(dialog.cfg['subtitle_mode'], 'off')
        self.assertFalse(dialog.cfg['frame_sub']['sub_enabled'])
        self.assertNotIn('sub_font_size', dialog.cfg['frame_sub'])
        self.assertNotIn('subtitles_before_fast_chop', dialog.cfg)
        self.assertFalse(dialog.cfg['frame_sub']['show_part_header'])
        reopened = self.dialog(**dialog.cfg)
        self.assertFalse(reopened.studio.chk_sub.isChecked())
        reopened.cmb_mode.setCurrentIndex(reopened.cmb_mode.findData('condense'))
        self.assertTrue(reopened.studio.ctrl_tabs.isTabVisible(reopened.studio._sub_tab))
        self.assertTrue(reopened.studio.chk_sub.isEnabled())
        self.assertTrue(reopened.studio.canvas.cfg['sub_enabled'])
        self.assertTrue(reopened.chk_q_sub.isChecked())
        self.assertEqual(reopened.cmb_sub_mode.currentData(), 'original')
        reopened._on_save()
        self.assertEqual(reopened.cfg['frame_sub']['sub_font_size'], DEFAULT_FRAME_SUB_CONFIG['sub_font_size'])
        self.assertFalse(reopened.cfg['frame_sub']['show_part_header'])
        self.assertNotIn('subtitles_before_fast_chop', reopened.cfg)

    def studio_window(self):
        win = self.gui.ReviewVideoV2Window.__new__(self.gui.ReviewVideoV2Window)
        self.gui.QMainWindow.__init__(win)
        self.addCleanup(win.deleteLater)
        win.db = Mock()
        win._selected_channel_id = lambda: 1
        win._remember_last_motif_config = Mock()
        win._refresh_all_views = Mock()
        return win

    def test_legacy_fast_chop_channel_cannot_enable_subtitles_in_standalone_studio(self):
        win = self.studio_window()
        win.db.get_channel.return_value = dict(name='QA', config=dict(
            work_mode='fast_chop', subtitle_mode='original', frame_sub=dict(sub_enabled=True),
        ))

        def apply(editor):
            self.assertFalse(editor.studio.ctrl_tabs.isTabVisible(editor.studio._sub_tab))
            self.assertFalse(editor.studio.canvas.cfg['sub_enabled'])
            editor.studio.chk_sub.click()
            editor.studio.chk_part_badge.click()
            editor._on_apply_clicked()
            return editor.result()

        with patch.object(self.gui.CapCutFrameSubDialog, 'exec', apply):
            win._open_studio_for_selected_channel()
        saved = win.db.upsert_channel.call_args.kwargs['config']
        self.assertFalse(saved['frame_sub']['sub_enabled'])
        self.assertEqual(saved['subtitle_mode'], 'off')
        self.assertFalse(saved['frame_sub']['show_part_badge'])
        self.assertNotIn('subtitles_before_fast_chop', saved)
        self.assertNotIn('sub_capcut_style', saved['frame_sub'])

    def test_either_legacy_off_switch_is_preserved_and_can_be_reenabled_in_standalone_studio(self):
        win = self.studio_window()
        for mode, enabled in [('off', True), ('translate', False)]:
            dialog = self.dialog(work_mode='review', subtitle_mode=mode, frame_sub=dict(sub_enabled=enabled))
            self.assertFalse(dialog.studio.chk_sub.isChecked())
            dialog._on_save()
            self.assertEqual(dialog.cfg['subtitle_mode'], 'off')
            self.assertFalse(dialog.cfg['frame_sub']['sub_enabled'])
            win.db.get_channel.return_value = dialog.channel
            with patch.object(self.gui, 'CapCutFrameSubDialog') as editor:
                editor.return_value.exec.return_value = self.gui.QDialog.DialogCode.Accepted
                editor.return_value.saved_cfg = dict(dialog.cfg['frame_sub'], sub_enabled=True)
                win._open_studio_for_selected_channel()
                self.assertFalse(editor.call_args.args[0]['sub_enabled'])
            saved = win.db.upsert_channel.call_args.kwargs['config']
            self.assertTrue(saved['frame_sub']['sub_enabled'])
            self.assertEqual(saved['subtitle_mode'], 'original')
