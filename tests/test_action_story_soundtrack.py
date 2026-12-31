"""Audio integration, output reuse and channel isolation for Action Story AI."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import action_story_output as output, review_soundtrack as audio
from core.bkt_db import merge_account_config
from core.config_manager import atomic_write_json
from review_engine import action_story as flow


class ActionSoundtrackTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_story_defaults_are_independent_of_review_music_and_original_audio(self):
        review = dict(review_music='off', review_music_trim_db=4, review_effects=False,
                      keep_original_audio=True, original_audio_volume_pct=90)
        self.assertEqual(audio.story_settings(review), dict(style='adaptive', trim_db=-2, effects=True, original_pct=0))
        old = output.action_settings('video', review)
        new = dict(review, action_music='drive', action_music_trim_db=-21, action_effects=False,
                   action_keep_original_audio=True, action_original_audio_volume_pct=15)
        self.assertEqual(output.action_settings('video', new), old)
        self.assertEqual(audio.story_settings(new), dict(style='drive', trim_db=-16, effects=False, original_pct=15))
        self.assertEqual(audio.story_settings(dict(new, action_original_audio_volume_pct=0))['original_pct'], 0)
        self.assertEqual(audio.story_settings(dict(new, action_original_audio_volume_pct=None))['original_pct'], 15)
        self.assertEqual(audio.story_settings(dict(action_music='off', action_music_trim_db=4)),
                         audio.story_settings(dict(action_music='off', action_music_trim_db=-6)))

    def test_refined_peak_in_second_shot_of_a_continuous_take_uses_final_speed_once(self):
        beat = dict(beat_id=1, role='hook', narration='Rain falls. A race car accelerates.',
                    action_anchors=[dict(shot_id='B', source_sec=16, keyword='leaves', audio_sec=1.)],
                    evidence=[dict(shot_id='A', intervals=[[7, 14]], action='standing still', srt_text='plane'),
                              dict(shot_id='B', intervals=[[14, 23]], action='walks out', peak_sec=18)],
                    planned_shots=[dict(shot_id='A', covered_shot_ids=['A','B'], src_start=10, src_end=19,
                                        final_start_sec=40, final_duration_sec=7.5)])
        before = json.dumps(beat)
        a, b = audio.story_timeline([beat], 'video', {'video': [(16,18)], 'other': [(8,19)]}, 1.2)
        self.assertEqual((a['start'], a['anchor_time'], a['speech']), (40., None, []))
        self.assertAlmostEqual(a['duration'] + b['duration'], 7.5)
        self.assertEqual((b['anchor_time'], b['speech'], b['shot_id']), (45., [(16,18)], 'B'))
        self.assertTrue(b['continues_previous'] and b['verified'] and b['action_story'])
        self.assertFalse(a['continues_previous'])
        self.assertEqual((a['visual'], b['visual']), ('standing still', 'walks out'))
        self.assertEqual(json.dumps(beat), before)

    def test_missing_evidence_never_borrows_motion_from_narration(self):
        beat=dict(beat_id=3, narration='A car accelerates', planned_shots=[
            dict(shot_id='A',src_start=10,src_end=11,final_start_sec=2,continues_previous=True)])
        clip, = audio.story_timeline([beat], 'source', {}, 1.25)
        self.assertTrue(clip['continues_previous'])
        self.assertEqual((clip['visual'],clip['verified'],clip['duration']), ('', False, .8))

    def test_audio_change_only_invalidates_unposted_outputs(self):
        original = audio.story_settings({})
        changed = audio.story_settings(dict(action_music='calm'))
        settings = output.action_settings('demo', dict(split_parts=2))
        def resume(opts):
            return output.action_checkpoint(self.folder, 1, 2, settings, audio_mix=opts)
        for uploaded in (False, True):
            with self.subTest(uploaded=uploaded), patch.object(output, 'verify_action_mp4') as verify:
                manifest = resume(original)
                for i in (1, 2):
                    path = self.folder/f'part_{i}.mp4'
                    path.write_bytes(b'keep')
                    output.store_action_part(self.folder,manifest,i,path,100,'demo','#tag',{})
                self.assertEqual(len(resume(original)['parts']), 2)
                if uploaded:
                    manifest['uploaded_parts'] = [1]
                    atomic_write_json(self.folder/'manifest.json',manifest)
                current = resume(changed)
                self.assertEqual(len(current['parts']), 2 if uploaded else 0)
                self.assertEqual(current['audio_mix'], original if uploaded else changed)
                self.assertEqual(verify.call_count,4 if uploaded else 2)
                self.assertEqual(path.read_bytes(), b'keep')
                if uploaded:
                    path.write_bytes(b'changed')
                    with self.assertRaises(RuntimeError):
                        resume(changed)

    @patch.object(output, 'verify_action_mp4')
    def test_legacy_uploaded_series_keeps_verified_files(self, verify):
        settings=output.action_settings('demo',dict(split_parts=1))
        old=output.action_checkpoint(self.folder, 1, 2, settings)
        path=self.folder/'part.mp4'
        path.write_bytes(b'posted')
        output.store_action_part(self.folder,old,1,path,100,'demo','#tag',{})
        old['uploaded_parts']=[1]
        atomic_write_json(self.folder/'manifest.json',old)
        resumed=output.action_checkpoint(self.folder,1,2,settings,audio_mix=audio.story_settings({}))
        self.assertEqual(resumed,old)
        verify.assert_called_once_with(path,100)

    def test_old_master_and_music_change_reuse_locked_beats_without_speech_or_planning(self):
        settings = output.action_settings('video', dict(final_speed=1.2,split_parts=1))
        plan_dir = self.folder/'plan'
        plan_dir.mkdir()
        key = output.settings_key(dict(settings,output=str(plan_dir)))
        work = self.folder/'runs'/key/'part_01'
        work.mkdir(parents=True)
        src, wav, master = self.folder/'input.mp4',work/'line.wav',work/'master.mp4'
        for path in (src, wav, master):
            path.touch()
        def stamp(p):
            return [p.stat().st_size,p.stat().st_mtime_ns]
        part = dict(beats=[dict(audio_path=str(wav))],output_mp4=str(master),expected_sec=98,
                    master_stamp=stamp(master),part_index=1)
        # An older auto mix exists, but its audio came from a single fixed track.
        part['audio_mix'] = dict(style='auto', trim_db=-2, effects=True, original_pct=0)
        saved = dict(settings=settings,source_stamp=stamp(src),parts=[part],voice_id='test',
                     music_profile=dict(detected_genre='action drama'))
        atomic_write_json(plan_dir/'action_plan.json',saved)
        pipe=Mock(cfg={})
        pipe.prepare_source.return_value=dict(source_video=str(src),proxy_video=str(src),duration_sec=600)
        pipe.make_job_dir.return_value=self.folder
        def run(**extra):
            flow.run_series(pipe,'video',dict(final_speed=1.2,split_parts=1,**extra),plan_dir)
        with patch.object(flow, 'analyze_source',side_effect=AssertionError), \
                patch.object(flow,'record_part',side_effect=AssertionError), patch.object(flow,'load_form'), \
                patch.object(flow,'verify_action_mp4',return_value={}), patch.object(flow,'BeatLockedEditor') as cls:
            render=cls.return_value.render
            render.return_value=dict(srt_path='')
            run()
            self.assertEqual(render.call_count,1)
            self.assertEqual(render.call_args.kwargs['review_analysis']['content_profile'], saved['music_profile'])
            self.assertEqual(render.call_args.kwargs['action_audio'],audio.story_settings({}))
            self.assertFalse(render.call_args.kwargs['keep_original_audio'])
            run()
            run(action_original_audio_volume_pct=90)
            self.assertEqual(render.call_count,1)
            run(action_music='calm')
            self.assertEqual(render.call_count,2)
            self.assertEqual(render.call_args.kwargs['action_audio']['style'],'calm')


class StoryAudioControls(unittest.TestCase):
    def test_visibility_and_separate_channel_values(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        import app_v2
        app = app_v2.QApplication.instance() or app_v2.QApplication([])
        config=merge_account_config(dict(work_mode='action_story',review_music='calm',review_music_trim_db=1,
                                         keep_original_audio=True,original_audio_volume_pct=55))
        dlg=app_v2.ChannelMotifDialog(dict(name='QA',config=config))
        self.addCleanup(dlg.deleteLater)
        self.assertEqual(dlg.cmb_story_music.currentData(), 'auto')
        self.assertEqual(dlg.cmb_story_music.currentText(), 'Tự đổi theo cảnh')
        self.assertEqual(dlg.cmb_review_music.itemText(dlg.cmb_review_music.findData('auto')), 'Tự chọn theo nội dung')
        self.assertFalse(dlg._story_sound.isHidden())
        self.assertFalse(dlg.chk_story_orig.isChecked())
        self.assertTrue(dlg.chk_story_fx.isChecked())
        self.assertEqual(dlg.spn_story_trim.value(),-2)
        dlg.cmb_story_music.setCurrentIndex(dlg.cmb_story_music.findData('off'))
        self.assertFalse(dlg.spn_story_trim.isEnabled())
        dlg.cmb_story_music.setCurrentIndex(dlg.cmb_story_music.findData('drive'))
        dlg.spn_story_trim.setValue(-4)
        dlg.chk_story_fx.setChecked(False)
        dlg.chk_story_orig.setChecked(True)
        dlg.spn_story_orig.setValue(12)
        for mode in ('review','condense','documentary','fast_chop','action_story'):
            dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData(mode))
            self.assertEqual(dlg._story_sound.isHidden(), mode!='action_story')
            self.assertEqual(dlg.chk_story_orig.isHidden(), mode!='action_story')
            self.assertEqual(dlg._review_sound.isHidden(), mode!='review')
        dlg._on_save()
        saved=merge_account_config(dlg.cfg)
        self.assertEqual(audio.story_settings(saved),dict(style='drive',trim_db=-4,effects=False,original_pct=12))
        self.assertEqual(audio.settings(saved),dict(style='calm',trim_db=1,effects=True))
        self.assertEqual((saved['keep_original_audio'],saved['original_audio_volume_pct']),(True,55))
