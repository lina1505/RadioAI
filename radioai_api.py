"""RadioAI V7 - API de démonstration académique (image -> CNN -> RAG -> 2 agents).
Dépendances : export Kaggle section 5.0, radioai_core.py, poids et prompts V3.
Aucune utilisation clinique ; image PNG/JPEG thoracique de face uniquement.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

ROOT = Path(os.environ.get('RADIOAI_BUNDLE_DIR', Path(__file__).resolve().parent / 'radioai_bundle'))
METHOD = 'MPNet_MedCPT_4phrases_same50'
MODEL = 'openai/gpt-oss-20b'
FINDINGS = ('cardiomegaly', 'opacity', 'atelectasis')
NAMES = ('anormal',) + FINDINGS
CODES = ('CHARACTERIZE', 'DISTINGUISH')
FRENCH = {
    'cardiomegaly': 'cardiomégalie', 'opacity': 'opacité pulmonaire',
    'atelectasis': 'atélectasie', 'infiltrate': 'infiltrat (terme descriptif non spécifique)',
    'consolidation': 'condensation pulmonaire (terme descriptif)',
}
GLOSSARY = {
    'cardiomegaly': "Cardiomégalie : silhouette cardiaque paraissant élargie sur la radiographie ; son interprétation dépend notamment de la projection.",
    'opacity': "Opacité pulmonaire : zone d'atténuation radiographique accrue ; ce terme ne précise pas à lui seul sa nature.",
    'atelectasis': "Atélectasie : diminution de l'aération d'une partie du poumon, habituellement associée à une perte de volume.",
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RadioAIRuntime:
    """Charge une fois les artifacts figés ; pas besoin des données TRAIN ou du notebook."""
    def __init__(self, root=ROOT):
        self.root = Path(root)
        manifest = _read_json(self.root / 'bundle_manifest.json')
        if (manifest.get('rag_method') != METHOD or
                manifest.get('rag_agent_in_production') is not False or
                manifest.get('abstention_fix') != 'python_empty_abstention_contract_v1'):
            raise RuntimeError('Contrat RAG/agents V7 non conforme.')
        for filename, sha in manifest['sha256'].items():
            p = self.root / filename
            if not p.is_file() or _digest(p) != sha:
                raise RuntimeError(f'Export absent ou modifié : {filename}')
        self.manifest = manifest
        self.lookup = _read_json(self.root / 'rag_by_query.json')
        if len(self.lookup) != 7:
            raise RuntimeError('Les sept requêtes RAG finales sont requises.')
        self.writer_prompt = (self.root / 'writer_v7_v3.txt').read_text(encoding='utf-8')
        self.verifier_prompt = (self.root / 'verifier_v7_v3.txt').read_text(encoding='utf-8')

        import importlib.util
        spec = importlib.util.spec_from_file_location('radioai_deployed_core', self.root / 'radioai_core.py')
        if not spec or not spec.loader:
            raise RuntimeError('radioai_core.py introuvable')
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        self.core = core
        self.vision = core.RadioAI(str(self.root / 'radioai_head.npz'),
                                   str(self.root / manifest['backbone_file']))
        if tuple(self.vision.names) != NAMES:
            raise RuntimeError('Ordre des quatre sorties CNN incompatible.')
        if not hasattr(core, 'cheap_reasons') or not hasattr(core, 'load_view_head'):
            raise RuntimeError('Utiliser radioai_core.py de la partie 2.19 (contrôles de vue).')
        self.view_w, self.view_b = core.load_view_head(str(self.root / 'radioai_view.npz'))
        self.adopt_orient = bool(manifest['adopt_orient'])
        if self.adopt_orient:
            self.orient_w, self.orient_b = core.load_orient_head(str(self.root / 'radioai_orient.npz'))
        self._api_lock = threading.Lock()  # l'inférence et l'API Groq sont séquentielles pour ce prototype
        self._last_call = 0.0

    def state_from_probs(self, prob):
        p = np.asarray([prob[n] for n in NAMES], dtype=float)
        if p.shape != (4,) or not np.isfinite(p).all():
            raise RuntimeError('Sortie CNN non finie / dimensions incorrectes')
        low = np.asarray(self.vision.t_low, dtype=float)
        high = np.asarray(self.vision.t_high, dtype=float)
        if low.shape != (4,) or high.shape != (4,):
            raise RuntimeError('Seuils CNN non conformes.')
        zones = np.where(p < low, 'LOW', np.where(p > high, 'HIGH', 'UNCERTAIN'))
        highs = [n for j, n in enumerate(NAMES) if j > 0 and zones[j] == 'HIGH']
        conflict = bool(zones[0] == 'LOW' and highs)
        if highs:
            route = 'FINDING_SPECIFIC'
        elif zones[0] == 'HIGH':
            route = 'ABNORMAL_UNKNOWN'
        elif zones[0] == 'LOW' and (zones[1:] == 'LOW').all():
            route = 'LOW_PROBABILITY'
        else:
            route = 'UNCERTAIN'
        return {
            'probabilities': {n: float(p[j]) for j, n in enumerate(NAMES)},
            'zones': {n: str(zones[j]) for j, n in enumerate(NAMES)},
            'high_findings': highs,
            'uncertain_findings': [n for j, n in enumerate(NAMES) if j > 0 and zones[j] == 'UNCERTAIN'],
            'inconsistent_predictions': conflict,
            'route': route,
        }

    def build_case(self, probability, exam_id):
        state = self.state_from_probs(probability)
        refs = []
        if state['route'] == 'FINDING_SPECIFIC':
            terms = {'cardiomegaly':'cardiomegaly', 'opacity':'pulmonary opacity', 'atelectasis':'atelectasis'}
            query = 'Chest radiograph demonstrating ' + ' and '.join(terms[n] for n in state['high_findings']) + '.'
            if query not in self.lookup:
                raise RuntimeError('Requête absente du RAG final, aucun fallback autorisé : ' + query)
            context = self.lookup[query]
            if context['retrieval_method'] != METHOD:
                raise RuntimeError('Méthode RAG non autorisée.')
            for r in context['references']:
                if (r['evidence_status'] != 'HISTORICAL_ONLY' or
                        not set(r['matched_targets']).issubset(set(state['high_findings'])) or
                        not isinstance(r['source_quote'], str) or not r['source_quote']):
                    raise RuntimeError('Référence historique invalide.')
                refs.append(dict(r))
            if len(refs) > 3 or len({r['rid'] for r in refs}) != len(refs):
                raise RuntimeError('Nombre/doublon de sources non conforme.')
        return {'exam_uid': exam_id, 'validation_row': None, 'state': state,
                'rag_status': 'OK_HISTORICAL_ONLY' if refs else 'ABSTAIN',
                'references': refs, 'rag_method': METHOD}

    def llm_json(self, role, prompt, payload):
        key = os.environ.get('GROQ_API_KEY','').strip()
        if not key:
            raise RuntimeError('GROQ_API_KEY absent')
        body = {'model':MODEL, 'temperature':0, 'max_completion_tokens':900,
                'reasoning_effort':'low','response_format':{'type':'json_object'},
                'messages':[{'role':'system','content':prompt},
                            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]}
        data = json.dumps(body,ensure_ascii=False).encode()
        waited = 0.0
        for attempt in range(4):
            pause = max(0.0, 3.0 - (time.monotonic()-self._last_call))
            if pause:
                time.sleep(pause)
            self._last_call = time.monotonic()
            req = urllib.request.Request('https://api.groq.com/openai/v1/chat/completions',
                method='POST', data=data, headers={
                    'Authorization':'Bearer '+key,'Content-Type':'application/json',
                    'Accept':'application/json','User-Agent':'RadioAI-Research/1.0'})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    response = json.loads(r.read().decode('utf-8'))
                obj = json.loads(response['choices'][0]['message']['content'])
                if not isinstance(obj,dict):
                    raise RuntimeError('Sortie LLM JSON non objet')
                return obj
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 3:
                    raise RuntimeError(f'Groq HTTP {e.code}') from e
                hint = e.headers.get('Retry-After')
                try: wait = float(hint) if hint else min(30.,4.*(2**(attempt+1)))
                except ValueError: wait = min(30.,4.*(2**(attempt+1)))
                wait = max(1.,wait+1.)
                waited += wait
                if waited > 100:
                    raise RuntimeError('Groq 429 : délai maximal dépassé') from e
                time.sleep(wait)
            except (urllib.error.URLError, TimeoutError) as e:
                raise RuntimeError(f'Groq indisponible : {type(e).__name__}') from e
        raise RuntimeError(f'{role} : échec Groq')

    @staticmethod
    def allowed_pairs(case, with_rag=True):
        if not with_rag: return set()
        return {(int(r['pid']), t) for r in case['references']
                for t in r['candidate_terms_auto_unverified']}

    def validate_draft(self, draft, case, with_rag):
        problems = []
        if not isinstance(draft, dict) or set(draft) != {'suggestions'}:
            return ['JSON du Writer : seules les suggestions sont autorisées']
        items = draft['suggestions']
        if not isinstance(items, list) or len(items) > 2:
            return ['Au maximum deux suggestions']
        allowed = self.allowed_pairs(case, with_rag)
        seen = set()
        for s in items:
            if not isinstance(s,dict) or set(s) != {'pid','term','question_code'}:
                problems.append('Structure de suggestion invalide'); continue
            pid, term, q = s['pid'], s['term'], s['question_code']
            if type(pid) is not int or not isinstance(term,str) or q not in CODES:
                problems.append('Identifiant / terme / question non conforme'); continue
            if (pid,term) not in allowed:
                problems.append('Suggestion non autorisée / absente des passages : '+str((pid,term)))
            if pid in seen:
                problems.append('Une seule suggestion par extrait historique')
            seen.add(pid)
        return problems

    def writer(self, case, with_rag, revision=None):
        refs = ([{'pid':r['pid'],'source_quote':r['source_quote'],
                  'matched_targets':r['matched_targets']}
                 for r in case['references']] if with_rag else [])
        allowed = [{'pid':pid,'term':term} for pid,term in sorted(self.allowed_pairs(case,with_rag))]
        return self.llm_json('writer',self.writer_prompt,{
            'cnn_state':case['state'], 'references_HISTORICAL_ONLY':refs,
            'allowed_candidates':allowed, 'with_rag':bool(with_rag), 'revision':revision})

    def verifier(self, case, draft, with_rag):
        refs = ([{'pid':r['pid'], 'source_quote':r['source_quote'],
                  'candidate_terms':r['candidate_terms_auto_unverified']}
                 for r in case['references']] if with_rag else [])
        data = self.llm_json('verifier',self.verifier_prompt,{
            'cnn_state':case['state'],'with_rag':bool(with_rag),
            'original_references_HISTORICAL_ONLY':refs, 'writer_proposal':draft})
        verdict, issues = data.get('verdict'), data.get('issues')
        if (set(data) != {'verdict','issues'} or verdict not in ('APPROVE','REVISE','REJECT') or
                not isinstance(issues,list) or not all(isinstance(x,str) for x in issues) or
                (verdict=='APPROVE' and issues) or (verdict!='APPROVE' and not issues)):
            raise RuntimeError('Sortie Verifier JSON invalide')
        return data

    def render(self, case, draft, with_rag, status):
        issues = self.validate_draft(draft,case,with_rag)
        if issues: raise ValueError('Brouillon non conforme : '+repr(issues))
        state = case['state']; zones=state['zones']; probs=state['probabilities']
        findings=[]; explained=[]
        for concept in FINDINGS:
            zone = str(zones[concept])
            if zone in ('HIGH','UNCERTAIN'):
                clause = ('Le CNN signale un possible élément de '+FRENCH[concept]
                          if zone == 'HIGH' else 'Signal CNN incertain pour '+FRENCH[concept])
                findings.append({'concept':concept,'cnn_zone':zone,
                                 'cnn_probability':round(float(probs[concept]),4),
                                 'statement':clause+' ; une lecture radiologique est nécessaire.'})
                explained.append({'concept':concept,'definition':GLOSSARY[concept]})
        if not findings:
            findings.append({'concept':'none_specific','cnn_zone':'UNRESOLVED',
                'statement':'Aucun des trois constats spécifiques n’est suffisamment étayé par le CNN pour être affirmé ; ceci n’exclut aucune anomalie.'})
        general = {
            'HIGH':'Le classifieur global signale une anomalie possible, non spécifiée à lui seul.',
            'UNCERTAIN':'Le classifieur global ne permet pas une conclusion fiable.',
            'LOW':'Le score global est bas ; cela ne prouve pas une radiographie normale.'
        }[str(zones['anormal'])]
        refs = {int(r['pid']):r for r in case['references']}
        documentary=[]
        for item in draft['suggestions']:
            r=refs[item['pid']];term=item['term'];name=FRENCH[term]
            uncertain = bool(re.search(r'\b(?:may|might|could|possible|possibly|perhaps|versus|vs|or)\b|\?',
                                       r['source_quote'],re.I))
            already_cnn = term in FINDINGS and str(zones[term]) in ('HIGH','UNCERTAIN')
            if item['question_code']=='DISTINGUISH':
                question=('Une référence historique évoque, pour un AUTRE patient, une alternative comprenant « '+name+
                          ' ». La lecture spécialisée de cette radiographie permet-elle de caractériser davantage le signal CNN, '
                          'sans présumer que cette description historique soit applicable ?')
            else:
                question=('Une référence historique mentionne « '+name+
                          ' ». Cette description peut-elle orienter une question de caractérisation à vérifier par le radiologue, '
                          'sans supposer sa présence chez le patient actuel ?')
            documentary.append({
                'question':question,'historical_term':term,'source_rid':r['rid'],
                'source_pid':r['pid'],'source_uid':r['uid'],'source_section':r['section'],
                'exact_historical_quote':r['source_quote'],
                'historical_uncertainty_in_quote_auto':uncertain,
                'new_descriptor_vs_cnn_auto':not already_cnn,
                'historical_uncertainty_notice':'Citation d’un AUTRE patient, possiblement ambiguë ; aucune applicabilité clinique présumée.',
                'evidence_status':'HISTORICAL_ONLY','applies_to_current_patient':False,
                'diagnosis_of_current_patient':False,
            })
        warnings=[]
        if state.get('inconsistent_predictions'):
            warnings.append('Signaux CNN discordants entre anomalie générale et constats spécifiques : incertitude majorée.')
        return {'title':'RadioAI — Prélecture expérimentale de radiographie thoracique',
                'intended_use':'Recherche et démonstration ; non destiné à la décision clinique.',
                'status':status,'exam_uid':case['exam_uid'],'cnn_general_signal':general,
                'suspected_visual_signals':findings,'prediction_warnings':warnings,
                'general_explanations':explained,'documentary_questions':documentary,
                'limits':('Aucune validation diagnostique clinique. Les scores du CNN sont incertains, les sources IU X-ray '
                          'sont historiques et non annotées cliniquement pour cet usage. '
                          'Ni diagnostic ni exclusion de maladie. Lecture radiologique et contexte clinique requis.')}

    def run_agents(self, case, with_rag=True, max_revisions=1):
        events=[]; revision=None; started=time.monotonic()
        for attempt in range(max_revisions+1):
            try:
                draft = self.writer(case,with_rag,revision)
            except Exception as e:
                events.append({'attempt':attempt,'stage':'WRITER_ERROR','error':str(e)[:150]})
                return self._fallback(case,with_rag,events,attempt,started,'WRITER_ERROR_FALLBACK')
            issues = self.validate_draft(draft,case,with_rag)
            if issues:
                events.append({'attempt':attempt,'stage':'PYTHON_REJECT','issues':issues})
                revision={'previous':draft,'issues':issues}
                continue
            try:
                check = self.verifier(case,draft,with_rag)
            except Exception as e:
                events.append({'attempt':attempt,'stage':'VERIFIER_ERROR','error':str(e)[:150]})
                return self._fallback(case,with_rag,events,attempt,started,'VERIFIER_ERROR_FALLBACK')
            raw_verdict = check['verdict']
            valid_empty = (draft == {'suggestions':[]} and not issues)
            if valid_empty and raw_verdict in ('REVISE','REJECT'):
                # Correctif 4.8b : ne change QUE le contrat d'abstention vide.
                events.append({'attempt':attempt,'stage':'VERIFIER','verdict':'APPROVE','issues':[],
                               'decision_source':'PYTHON_ABSTENTION_CONTRACT',
                               'llm_original_verdict':raw_verdict,
                               'llm_original_issues':check['issues']})
                return self._approved(case,draft,with_rag,events,attempt,started)
            events.append({'attempt':attempt,'stage':'VERIFIER','verdict':raw_verdict,
                           'issues':check['issues']})
            if raw_verdict == 'APPROVE':
                return self._approved(case,draft,with_rag,events,attempt,started)
            if raw_verdict == 'REJECT':
                break
            revision={'previous':draft,'issues':check['issues']}
        return self._fallback(case,with_rag,events,max_revisions,started,'REJECTED_FALLBACK')

    def _approved(self,case,draft,with_rag,events,attempt,started):
        report=self.render(case,draft,with_rag,'APPROVED_RESEARCH_ONLY')
        assert all(q['evidence_status']=='HISTORICAL_ONLY' and
                   q['applies_to_current_patient'] is False
                   for q in report['documentary_questions'])
        return {'status':'APPROVED','with_rag':with_rag,'trace':events,'revisions':attempt,
                'report':report,'elapsed_s':round(time.monotonic()-started,2)}

    def _fallback(self,case,with_rag,events,attempt,started,status):
        return {'status':status,'with_rag':with_rag,'trace':events,'revisions':attempt,
                'report':self.render(case,{'suggestions':[]},False,'SAFE_FALLBACK'),
                'elapsed_s':round(time.monotonic()-started,2)}

    def prepare_image(self,content,filename):
        bio=io.BytesIO(content)
        try:
            with Image.open(bio) as pic:
                if pic.format not in ('PNG','JPEG'):
                    raise ValueError('Seulement PNG/JPEG ; DICOM non supporté.')
        except (UnidentifiedImageError,OSError,ValueError) as e:
            raise ValueError('Image PNG/JPEG invalide : '+str(e)) from e
        bio.seek(0)
        image,wh=self.core.load_gray_256(bio)
        reasons=self.core.cheap_reasons(image,wh)
        if reasons:
            raise ValueError('Contrôle d’entrée : '+', '.join(map(str,reasons)))
        pred=self.vision.predict(image)
        embedding=pred['emb']
        pview=self.core.view_prob(embedding,self.view_w,self.view_b)
        if pview > 0.5:
            raise ValueError('Vue de profil probable : seulement radiographie de face.')
        prot=None
        if self.adopt_orient:
            prot=self.core.orient_prob(embedding,self.orient_w,self.orient_b)
            if prot > 0.5:
                raise ValueError('Orientation incorrecte probable : image non analysée.')
        exam_id='upload-'+uuid.uuid4().hex[:12]
        case=self.build_case(pred['p'],exam_id)
        return {'schema_version':'radioai.n8n.prepared.v1', 'request_id':exam_id,
                'input':{'filename':Path(filename or 'image').name,'width':int(wh[0]),
                         'height':int(wh[1]),'probable_lateral_score':round(float(pview),4),
                         'probable_rotation_score':None if prot is None else round(float(prot),4)},
                'case':case, 'vision':case['state'], 'rag':{'method':METHOD,
                    'n_historical_references':len(case['references']),
                    'references':case['references'],'status':case['rag_status'],
                    'historical_only':True},
                'clinical_validation':False}

    def process_image(self,content,filename):
        prepared=self.prepare_image(content,filename)
        return self.process_case(prepared['case'], prepared)

    def process_case(self,case,prepared=None):
        result=self.run_agents(case,with_rag=True)
        return {'schema_version':'radioai.n8n.v1',
                'request_id':case['exam_uid'],
                'vision':case['state'],
                'rag':{'method':METHOD,
                    'n_historical_references':len(case['references']),
                    'references':case['references'],'status':case['rag_status'],
                    'historical_only':True},
                'agents':{'writer':'V3','verifier':'V3','status':result['status'],
                          'revisions':result['revisions'],'trace':result['trace'],
                          'elapsed_s':result['elapsed_s']},
                'report':result['report'], 'clinical_validation':False,
                'input':prepared['input'] if prepared else None}


_runtime = None
_runtime_lock = threading.Lock()


def get_runtime():
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime=RadioAIRuntime()
    return _runtime


app=FastAPI(title='RadioAI V7 — research-only', version='1.0.0')


def _auth(value):
    expected=os.environ.get('RADIOAI_API_KEY','').strip()
    if not expected or not value or not secrets.compare_digest(value,expected):
        raise HTTPException(status_code=401,detail='Clé API RadioAI manquante ou incorrecte')


@app.get('/health')
def health(x_radioai_key: str|None=Header(default=None)):
    _auth(x_radioai_key)
    rt=get_runtime()
    return {'status':'ready' if os.environ.get('GROQ_API_KEY') else 'model_ready_groq_key_missing',
            'rag_method':rt.manifest['rag_method'],
            'prompts':['Writer V3','Verifier V3'], 'groq_configured':bool(os.environ.get('GROQ_API_KEY')),
            'clinical_validation':False}


@app.post('/analyze')
async def analyze(file: UploadFile=File(...), x_radioai_key: str|None=Header(default=None)):
    _auth(x_radioai_key)
    raw=await file.read(8*1024*1024+1)
    if not raw or len(raw)>8*1024*1024:
        raise HTTPException(status_code=413, detail='Image vide ou supérieure à 8 Mo')
    try:
        rt=get_runtime()
        with rt._api_lock:
            return rt.process_image(raw,file.filename or 'image')
    except ValueError as e:
        raise HTTPException(status_code=422,detail={'code':'INPUT_REJECTED','reason':str(e)}) from e
    except Exception:
        # Fail closed : ne pas renvoyer le traceback, les secrets ou les données sensibles.
        raise HTTPException(status_code=503,detail={'code':'PIPELINE_FAILED','message':'RadioAI non disponible ; aucun rapport généré.'})


def _sign_case(case, ts):
    secret=os.environ.get('RADIOAI_API_KEY','').encode('utf-8')
    if not secret:
        raise RuntimeError('RADIOAI_API_KEY absent')
    canonical=json.dumps({'case':case,'ts':ts},sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    return hmac.new(secret,canonical,hashlib.sha256).hexdigest()


@app.post('/prepare')
async def prepare(file: UploadFile=File(...), x_radioai_key: str|None=Header(default=None)):
    """Étape visible n8n 1 : contrôles image, CNN, cache RAG V7. Aucun appel LLM."""
    _auth(x_radioai_key)
    raw=await file.read(8*1024*1024+1)
    if not raw or len(raw)>8*1024*1024:
        raise HTTPException(status_code=413,detail='Image vide ou supérieure à 8 Mo')
    try:
        rt=get_runtime()
        with rt._api_lock:
            prepared=rt.prepare_image(raw,file.filename or 'image')
        ts=int(time.time())
        prepared['token']={'ts':ts,'sig':_sign_case(prepared['case'],ts)}
        return prepared
    except ValueError as e:
        raise HTTPException(status_code=422,detail={'code':'INPUT_REJECTED','reason':str(e)}) from e
    except Exception:
        raise HTTPException(status_code=503,detail={'code':'PREPARE_FAILED','message':'Analyse non disponible.'})


@app.post('/agents')
async def run_agents_endpoint(payload:dict, x_radioai_key: str|None=Header(default=None)):
    """Étape visible n8n 2 : Writer V3 -> Validator -> Verifier V3 -> 4.8b."""
    _auth(x_radioai_key)
    case=payload.get('case'); token=payload.get('token')
    if not isinstance(case,dict) or not isinstance(token,dict):
        raise HTTPException(status_code=400,detail='case/token manquants')
    ts=token.get('ts');sig=token.get('sig')
    if type(ts) is not int or not isinstance(sig,str) or abs(time.time()-ts)>900:
        raise HTTPException(status_code=401,detail='Jeton expiré ou invalide')
    expected=_sign_case(case,ts)
    if not hmac.compare_digest(sig,expected):
        raise HTTPException(status_code=401,detail='Cas altéré entre les étapes')
    try:
        rt=get_runtime()
        with rt._api_lock:
            return rt.process_case(case)
    except Exception:
        raise HTTPException(status_code=503,detail={'code':'AGENTS_FAILED','message':'Exécution indisponible.'})
