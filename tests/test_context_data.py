"""Training-only protocol checks with synthetic identities and no private I/O."""
from copy import deepcopy
from contextlib import ExitStack,redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import context_data
from dataio import DATASET,REVISION


def row(shard,index,label=0,**changes):
    prefix=f'{shard}:{index}'
    result={column:prefix+':'+column for column in context_data.IDENTITIES}
    result.update(source_shard=shard,source_row=index,y=label,url_invalid=0,
        diag_ranked=0,diag_shared_content=0,diag_reputation_time_valid=1,
        ctx_private_suffix=0,path_log_chars=np.log1p(8),query_parameter_count=0,
        link_count=20,html_bytes=100000)
    result.update(changes)
    return result


def keys(frame):
    return list(zip(frame.source_shard,frame.source_row))


class IdentityComponentTests(unittest.TestCase):
    def test_transitive_bridge_across_identity_types_connects_every_row(self):
        rows=[row('a',i) for i in range(5)]
        rows[1]['domain_group']=rows[0]['domain_group']
        rows[2]['url_group']=rows[1]['url_group']
        rows[3]['ctx_normalized_text_group']=rows[2]['ctx_normalized_text_group']
        groups=context_data.identity_components(pd.DataFrame(rows))
        self.assertEqual(len(set(groups[:4])),1)
        self.assertNotEqual(groups[0],groups[4])

    def test_identical_hash_in_different_columns_is_not_a_shared_identity(self):
        a=row('a',0,domain_group='same-hash')
        b=row('a',1,url_group='same-hash')
        groups=context_data.identity_components(pd.DataFrame([a,b]))
        self.assertNotEqual(groups[0],groups[1])

    def test_unknown_missing_identities_do_not_connect_unrelated_rows(self):
        rows=[]
        for i,missing in enumerate(['',None,np.nan,pd.NA]):
            rows.append({**row('a',i),**dict.fromkeys(context_data.IDENTITIES,missing)})
        groups=context_data.identity_components(pd.DataFrame(rows))
        self.assertEqual(len(set(groups)),4)

    def test_normalized_text_connects_different_domains_and_labels(self):
        a=row('a',0,label=0,ctx_normalized_text_group='shared-visible-text')
        b=row('b',0,label=1,ctx_normalized_text_group='shared-visible-text')
        groups=context_data.identity_components(pd.DataFrame([a,b],index=[80,40]))
        self.assertEqual(groups[0],groups[1])

    def test_empty_frame_has_no_components(self):
        groups=context_data.identity_components(pd.DataFrame(columns=context_data.IDENTITIES))
        self.assertEqual(len(groups),0)


class SourcePlanValidationTests(unittest.TestCase):
    def make_plan(self):
        names=['000','001','055','027','026','021','007']
        sources=[dict(path=f'data/train-{n}.parquet',size=100,lfs=dict(oid='a'*64,size=100)) for n in names]
        return dict(schema_version=1,dataset=DATASET,revision=REVISION,seed=42,
            rows_per_extra_shard=6000,source_files=sources,
            extra_shards=[x['path'] for x in sources[3:]],extra_download_budget_bytes=1000,
            additional_source_bytes=400,official_test_accessed=False)

    def test_valid_pinned_training_plan_is_accepted(self):
        context_data.validate_source_plan(self.make_plan())

    def test_official_test_and_path_traversal_sources_are_rejected(self):
        for path in ['data/test-000.parquet','data/../train-027.parquet','data/train-027.parquet/extra']:
            with self.subTest(path=path):
                plan=self.make_plan();plan['source_files'][3]['path']=path
                with self.assertRaises(ValueError):context_data.validate_source_plan(plan)

    def test_changed_dataset_revision_or_checksum_is_rejected(self):
        plans=[]
        plan=self.make_plan();plan['revision']='0'*40;plans.append(plan)
        plan=self.make_plan();plan['dataset']='other/dataset';plans.append(plan)
        plan=self.make_plan();plan['source_files'][0]['lfs']['oid']='not-a-sha256';plans.append(plan)
        for plan in plans:
            with self.assertRaises(ValueError):context_data.validate_source_plan(plan)

    def test_duplicate_sources_and_missing_original_shards_are_rejected(self):
        duplicate=self.make_plan();duplicate['source_files'].append(deepcopy(duplicate['source_files'][0]))
        missing=self.make_plan();missing['source_files']=missing['source_files'][1:]
        for plan in [duplicate,missing]:
            with self.assertRaises(ValueError):context_data.validate_source_plan(plan)

    def test_extra_source_disagreement_and_excess_download_are_rejected(self):
        mismatch=self.make_plan();mismatch['extra_shards'][0]='data/train-099.parquet'
        too_large=self.make_plan();too_large['source_files'][3]['size']=context_data.EXTRA_BUDGET+1
        excessive_budget=self.make_plan();excessive_budget['extra_download_budget_bytes']=context_data.EXTRA_BUDGET+1
        for plan in [mismatch,too_large,excessive_budget]:
            with self.assertRaises(ValueError):context_data.validate_source_plan(plan)


class QuarantinedSplitTests(unittest.TestCase):
    def base(self):
        old=[row('old.parquet',0,label=0),row('old.parquet',1,label=1),
             row('old.parquet',2,label=0),row('old.parquet',3,label=1)]
        original=pd.DataFrame(old)
        # Frozen order deliberately differs from extraction order.
        train=original.iloc[[3,0]].copy()
        dev=original.iloc[[2,1]].copy()
        return old,original,train,dev

    def execute(self,old,extras,original,train,dev,extra_files_first=False):
        names=['new.parquet','old.parquet'] if extra_files_first else ['old.parquet','new.parquet']
        plan=dict(source_files=[dict(path='data/'+name) for name in names])
        frames={'pilot_features.parquet':original,'old.parquet':pd.DataFrame(old),
                'new.parquet':pd.DataFrame(extras,columns=pd.DataFrame(old).columns)}
        def read(path,*args,**kwargs):return frames[Path(path).name].copy()
        with ExitStack() as stack:
            stack.enter_context(patch.object(context_data,'source_plan',return_value=plan))
            stack.enter_context(patch.object(context_data.pd,'read_parquet',side_effect=read))
            stack.enter_context(patch('boosting_benchmark.benchmark_split',return_value=(train,dev,dict(frozen=True))))
            stack.enter_context(patch.object(pd.DataFrame,'to_parquet'))
            stack.enter_context(patch.object(context_data,'write_json'))
            stack.enter_context(redirect_stdout(io.StringIO()))
            return context_data.quarantined_split(Path('work/nonexistent-context-protocol-fixture'))

    def test_extra_bridges_remove_connected_old_core_and_preserve_dev_order(self):
        old,original,train,dev=self.base()
        bridge_a=row('new.parquet',0,html_group=old[0]['html_group'],ctx_site_group='bridge-site')
        bridge_b=row('new.parquet',1,ctx_site_group='bridge-site',ctx_normalized_text_group=old[1]['ctx_normalized_text_group'])
        safe=row('new.parquet',2,label=1,diag_ranked=1)
        core,expanded,actual_dev,report=self.execute(old,[bridge_a,bridge_b,safe],original,train,dev)
        self.assertEqual(keys(core),[('old.parquet',3)])
        self.assertEqual(keys(expanded),[('old.parquet',3),('new.parquet',2)])
        self.assertEqual(keys(actual_dev),keys(dev))
        self.assertEqual(actual_dev.y.tolist(),dev.y.tolist())
        self.assertEqual(report['quarantined_rows'],3)
        self.assertEqual(report['quarantined_old_train_rows'],1)
        self.assertFalse(any(report['identity_overlap'].values()))

    def test_core_duplicates_take_priority_and_conflicting_labels_are_excluded(self):
        old,original,train,dev=self.base()
        duplicate={**old[0],**dict(source_shard='new.parquet',source_row=0)}
        bad_a=row('new.parquet',1,label=0,url_group='conflicting-url',html_group='conflicting-html')
        bad_b=row('new.parquet',2,label=1,url_group='conflicting-url',html_group='conflicting-html')
        invalid=row('new.parquet',3,label=1,url_invalid=1)
        safe=row('new.parquet',4,label=1)
        core,expanded,actual_dev,report=self.execute(old,[duplicate,bad_a,bad_b,invalid,safe],original,train,dev,True)
        self.assertEqual(keys(core),keys(train))
        self.assertEqual(keys(expanded),keys(train)+[('new.parquet',4)])
        self.assertEqual(keys(actual_dev),keys(dev))
        self.assertEqual(report['conflicting_rows'],2)

    def test_unknown_text_identity_is_ignored_in_both_graph_and_overlap_audit(self):
        old,original,train,dev=self.base()
        for record in old:record['ctx_normalized_text_group']=None
        extra=row('new.parquet',0,label=1,ctx_normalized_text_group=None)
        core,expanded,actual_dev,report=self.execute(old,[extra],original,train,dev)
        self.assertEqual(keys(core),keys(train))
        self.assertEqual(len(expanded),3)
        self.assertEqual(keys(actual_dev),keys(dev))
        self.assertEqual(report['quarantined_rows'],0)
        self.assertFalse(any(report['identity_overlap'].values()))

    def test_missing_frozen_member_fails_before_any_fit(self):
        old,original,train,dev=self.base()
        with self.assertRaisesRegex(ValueError,'rows lost'):
            self.execute(old[:-1],[row('new.parquet',0)],original,train,dev)


if __name__=='__main__':unittest.main()
