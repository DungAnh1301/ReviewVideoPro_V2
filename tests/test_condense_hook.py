"""Opening-first cuts, chronological bodies and subtitle playback clocks."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from review_engine import smart_condenser as sc
from review_engine.condense_hook import choose_opening_hook


def atoms(count=20, step=6.):
    return [dict(index=i+1, atom_id=f'a_{i+1:04d}', source_id='V1', kind='speech',
                 start=step*i+.2, end=step*i+step-.2, safe_in=step*i, safe_out=step*(i+1),
                 text=f'Complete sentence number {i+1}.', member_cues=[]) for i in range(count)]


class CondenseHookTests(unittest.TestCase):
    def plan(self, response, run=2, revise=None, rows=None, duration=120.):
        rows = rows or atoms()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        calls = []
        def ask(system, user, **kwargs):
            calls.append((system, user))
            if 'senior story' in system:
                return copy.deepcopy(revise or dict(approved=True))
            return copy.deepcopy(response)
        llm = Mock(ask_json=ask)
        with patch.object(sc, 'build_editorial_timeline_atoms', return_value=rows):
            plan = sc.SmartCondensePlanner(llm).plan_single_video(
                folder, 'offline', 'source.mp4', 'A test story', duration, {}, [],
                keep_percent=80, final_speed=1.2, run_index=run)
        saved = json.loads((folder/'condense_plan.json').read_text(encoding='utf8'))
        self.assertEqual(saved, plan.to_dict())
        return plan, calls

    @staticmethod
    def response(hook=True):
        result = dict(segments=[dict(start_atom='a_0001',end_atom='a_0008',role='setup'),
                                dict(start_atom='a_0011',end_atom='a_0020',role='climax_scene')])
        if hook:
            result['opening_hook'] = dict(start_atom='a_0011',end_atom='a_0012',summary='An unexpected discovery')
        return result

    def check_plan(self, plan):
        hook, *body = plan.blocks
        self.assertEqual(hook.role, 'hook_flash')
        self.assertEqual(sum(b.role == 'hook_flash' for b in plan.blocks), 1)
        self.assertGreater(hook.src_start, body[0].src_start)
        self.assertEqual(hook.out_start, 0)
        self.assertGreaterEqual(hook.out_duration_sec, 3.)
        self.assertLessEqual(hook.out_duration_sec, 14.)
        self.assertEqual([b.src_start for b in body], sorted(b.src_start for b in body))
        for a,b in zip(plan.blocks, plan.blocks[1:]):
            self.assertAlmostEqual(a.out_end, b.out_start, places=2)
        self.assertAlmostEqual(sum(b.src_duration_sec for b in plan.blocks), plan.actual_src_dur_sec, places=2)
        self.assertAlmostEqual(plan.blocks[-1].out_end, plan.est_output_dur_sec, places=2)
        return hook, body

    def test_all_five_variants_start_with_one_hook_and_keep_the_ending(self):
        for run in range(1,6):
            with self.subTest(run=run):
                plan,calls = self.plan(self.response(),run)
                hook,body = self.check_plan(plan)
                self.assertEqual((hook.src_start,hook.src_end),(60.,72.))
                self.assertEqual(body[-1].src_end,120.)
                self.assertIn('MANDATORY FLASH-FORWARD', calls[0][1])
                self.assertIn('opening_hook', calls[0][1])

    def test_missing_or_invalid_hook_recovers_from_director_selected_body(self):
        for candidate in (None, {},dict(start_atom='a_9999',end_atom='a_9999'),dict(start=float('nan'),end=90)):
            response=self.response(False)
            response['opening_hook']=candidate
            plan,_=self.plan(response)
            self.check_plan(plan)
            self.assertTrue(any('AI chưa chọn hook' in w for w in plan.warnings))

    def test_critic_revising_chapters_cannot_sort_hook_into_body(self):
        revised = dict(approved=False, notes='Restore context',segments=self.response(False)['segments'])
        plan,_=self.plan(self.response(),revise=revised)
        hook,_=self.check_plan(plan)
        self.assertEqual(hook.src_start,60.)

    def test_legacy_leading_hook_is_kept_without_a_second_opener(self):
        response=self.response(False)
        response['segments'].insert(0,dict(start_atom='a_0011',end_atom='a_0012',role='hook_flash'))
        plan,_=self.plan(response)
        self.check_plan(plan)

    def test_long_video_chunking_still_produces_one_opening(self):
        rows=atoms(740,5.)
        response=dict(opening_hook=dict(start_atom='a_0600',end_atom='a_0601'),segments=[
            dict(start_atom='a_0001',end_atom='a_0350',role='setup'),
            dict(start_atom='a_0351',end_atom='a_0740',role='climax_scene')])
        plan,calls=self.plan(response,rows=rows,duration=3700.)
        self.check_plan(plan)
        self.assertEqual(len([p for s,p in calls if 'SOURCE TIME TO KEEP IN THIS SECTION' in p]),2)

    def test_visual_hook_is_bounded_and_speech_is_never_cut_midword(self):
        rows=atoms()
        body=[dict(src_start=0.,src_end=120.,source_id='V1',role='core_scene')]
        before=copy.deepcopy([rows,body])
        hook,_=choose_opening_hook([dict(src_start=61.,src_end=68.)],body,rows,120.,1.2)
        self.assertNotEqual((hook['src_start'],hook['src_end']),(61.,68.))
        self.assertEqual([rows,body],before)
        visual=[dict(index=1,source_id='V1',kind='visual',safe_in=0.,safe_out=120.,start=0.,end=120.)]
        hook,_=choose_opening_hook([dict(src_start=65.,src_end=110.)],body,visual,120.,1.2)
        self.assertAlmostEqual((hook['src_end']-hook['src_start'])/1.2,7.)

    def test_preview_and_signoff_are_excluded_from_hooks(self):
        hook,_=choose_opening_hook([dict(src_start=108.,src_end=120.)],
            [dict(src_start=0.,src_end=60.,role='setup')],atoms(),120.,1.2,blocked_indices={19,20})
        self.assertLess(hook['src_end'],108.)

    def test_replayed_source_captions_map_to_both_hook_and_body(self):
        plan,_=self.plan(self.response())
        cues=[dict(start=61.,end=62.,text='A discovery.'),dict(start=1.,end=2.,text='Earlier context.')]
        mapped=sc.map_subtitles_to_condensed_timeline({1:cues},plan.blocks)
        repeats=[c for c in mapped if c['text']=='A discovery.']
        self.assertEqual(len(repeats),2)
        self.assertAlmostEqual(repeats[0]['start'],1./1.2,places=2)
        self.assertGreater(repeats[1]['start'],repeats[0]['end'])


@unittest.skipUnless(os.environ.get('CONDENSE_HOOK_FFMPEG_TEST') and shutil.which('ffmpeg'),
                     'Set CONDENSE_HOOK_FFMPEG_TEST=1 for real MP4 and draft rendering')
class CondenseHookRenderTests(unittest.TestCase):
    def test_hook_body_source_frames_audio_and_captions_share_one_clock(self):
        import numpy as np
        from core import hardware_manager
        from review_engine.condense_renderer import CondenseRenderer
        folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        source=folder/'source.mp4'
        inputs=[]
        for color in ('red','green','blue','yellow'):
            inputs+=['-f','lavfi','-i',f'color={color}:s=320x180:r=30:d=4']
        graph=''.join(f'[{i}:v]' for i in range(4))+'concat=n=4:v=1:a=0[v]'
        subprocess.run(['ffmpeg','-v','error','-nostdin',*inputs,'-f','lavfi','-i',
            'sine=frequency=300:sample_rate=48000:duration=16','-filter_complex',graph,
            '-map','[v]','-map','4:a','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',
            '-c:a','aac',str(source)],check=True,capture_output=True,timeout=40)
        order=[(8.,12.,'hook_flash'),(0.,4.,'setup'),(4.,8.,'core_scene'),(12.,16.,'resolution')]
        blocks=[sc.SelectedBlock(i+1,1,'V1',str(source),start,end,3.2*i,3.2*(i+1),1.25,role)
                for i,(start,end,role) in enumerate(order)]
        plan=sc.SelectionPlan('single_speech',16.,80.,16.,16.,1.25,12.8,4,4.,blocks=blocks)
        cues=[dict(start=i*4+.3,end=i*4+1.5,text=f'Color {i} sentence one.') for i in range(4)]
        cues += [dict(start=i*4+2.1,end=i*4+3.5,text=f'Color {i} sentence two.') for i in range(4)]
        form=dict(canvas=dict(width=320,height=180,fps=30),editing={},subtitles={'burn_in':False},audio={})
        with patch.object(hardware_manager,'get_hardware_profile',return_value={'encoder':'libx264'}):
            renderer=CondenseRenderer(form,random_mirror=False)
        with patch.object(renderer.base_editor,'_encoder_args',return_value=['-c:v','libx264','-preset','ultrafast']), \
                patch.object(renderer,'_rescue_bgm_masked_cues_in_blocks',side_effect=lambda **kw:kw['cues_by_source']):
            result=renderer.render_plan(plan,{1:cues},folder/'mp4',folder/'result.mp4',final_speed=1.25)
            self.assertTrue(all(s['playback_speed']==1.25 for s in result['segment_manifest']))
            self.assertAlmostEqual(result['duration_sec'],12.8,delta=.10)
            for i,channel in enumerate((2,0,1,0)):
                raw=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-ss',str(i*3.2+1),'-i',
                    str(folder/'result.mp4'),'-frames:v','1','-vf','scale=16:16','-pix_fmt','rgb24','-f','rawvideo','-'])
                means=np.frombuffer(raw,np.uint8).reshape(-1,3).mean(0)
                if i == 3:
                    # Yellow has both red and green. Do not assume their order
                    # after the renderer's color transform and YUV round trip.
                    self.assertGreater(float(min(means[:2])-means[2]),80.)
                else:
                    self.assertEqual(int(means.argmax()),channel)
            mapped=result['mapped_cues']
            self.assertEqual(mapped[0]['text'],'Color 2 sentence one.')
            self.assertAlmostEqual(mapped[2]['start'],3.2+.3/1.25,delta=.05)
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
                'stream=codec_type,start_time,duration','-of','json',str(folder/'result.mp4')]))['streams']
            self.assertLess(abs(float(info[0]['duration'])-float(info[1]['duration'])),.1)
            self.assertEqual({s['codec_type'] for s in info},{'video','audio'})
            draft=renderer.render_plan(plan,{1:cues},folder/'draft',folder/'draft.mp4',
                                       final_speed=1.25,skip_master_mp4=True)
            self.assertFalse((folder/'draft.mp4').exists())
            self.assertEqual(draft['segment_manifest'][0]['role'],'hook_flash')
            self.assertEqual(len(draft['segment_manifest']),4)
