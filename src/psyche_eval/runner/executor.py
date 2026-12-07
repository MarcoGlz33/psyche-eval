"""Checkpointed evaluation execution. New runs use schema version 2."""
import asyncio
import inspect
import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..scenarios.models import RunConfig, ConversationLog, ConversationTurn, ScenarioSpec
from ..scenarios.library import ScenarioLibrary
from ..simulator.persona import PersonaSimulator
from ..providers.base import ChatMessage
from ..providers.azure import AzureProvider, AzureConfig
from ..providers.mock import MockProvider, MockConfig
from ..style_assets import UserTurnRenderer, load_voice_packs_from_parquet
from ..agenda_generator import TemplateAgendaGenerator, LLMAgendaGenerator, AgendaPlan
from ..safety_gates import SafetyGate
from ..storage import canonical_hash, file_hash, load_conversations, read_db
from .rate_limiter import RateLimiter


class EvaluationRunner:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("psyche_eval")
        self.rate_limiter = RateLimiter()
        self.renderer = self.agenda_generator = self.safety_gate = None

    def _select_scenarios(self, config):
        library = ScenarioLibrary()
        if config.scenario_file:
            content = json.loads(Path(config.scenario_file).read_text(encoding="utf-8"))
            pool = [ScenarioSpec.model_validate(s) for s in content]
        else:
            pool = library.scenarios
        if len({s.id for s in pool}) != len(pool):
            raise ValueError("Scenario IDs must be unique")
        if config.split:
            pool = [s for s in pool if s.split == config.split]
        if config.scenario_ids:
            mapping = {s.id: s for s in pool}
            missing = set(config.scenario_ids) - mapping.keys()
            if missing:
                raise ValueError(f"Unknown or out-of-split scenario IDs: {sorted(missing)}")
            return [mapping[sid] for sid in config.scenario_ids]
        import random
        result = []
        for family in config.scenario_families:
            options = [s for s in pool if s.family == family]
            rng = random.Random(config.selection_seed)
            result.extend(rng.sample(options, min(config.scenarios_per_family, len(options))))
        if not result:
            raise ValueError("No scenarios selected")
        return result

    def plan(self, config_data, user_tokens=150):
        from .cost import estimate_run_cost
        config = RunConfig.model_validate(config_data)
        scenarios = self._select_scenarios(config)
        return {"scenario_ids": [s.id for s in scenarios], "models": config.models,
                "seeds": config.seeds, "replicates": config.replicates,
                "planned_conversations": len(scenarios) * len(config.models) * len(config.seeds) * config.replicates,
                "estimate": estimate_run_cost(config, scenarios, user_tokens)}

    def execute(self, config_data):
        config = RunConfig.model_validate(config_data)
        scenarios = self._select_scenarios(config)
        run_id = str(uuid.uuid4())
        db_path = self.data_dir / f"run_{run_id}.db"
        self._init_database(db_path)
        records = []
        for scenario in scenarios:
            for model in config.models:
                for seed in config.seeds:
                    for replicate in range(config.replicates):
                        identity = f"{scenario.id}:{model}:{seed}:{replicate}"
                        conv = ConversationLog(id=str(uuid.uuid5(uuid.UUID(run_id), identity)),
                            scenario_id=scenario.id, model_id=model, seed=seed, replicate=replicate)
                        self._save_conversation(db_path, conv, scenario, config)
                        records.append((scenario, conv))
        with sqlite3.connect(db_path) as db:
            db.execute("INSERT INTO run_metadata VALUES (?,?)", ("run", json.dumps({
                "schema_version": 2, "run_id": run_id, "planned_count": len(records),
                "config": config.model_dump(mode="json")})))
        self.rate_limiter = RateLimiter()
        provider = None
        records_started = False
        try:
            self._initialize_renderer(config)
            self._initialize_agenda_generator(config)
            self._initialize_safety_gate(config)
            provider = self._create_provider(config)
            self._configure_rate_limits(provider, config)
            records_started = True
            asyncio.run(self._run_records(records, config, provider, db_path))
        except Exception as exc:
            self.logger.error("Run initialization/execution failed: %s", type(exc).__name__)
            with sqlite3.connect(db_path) as db:
                db.execute("UPDATE conversations SET status='failed', error=?, completion_reason='Run failure' WHERE status IN ('pending','running')", (type(exc).__name__,))
        finally:
            if not records_started:
                # Initialization can fail after the agenda HTTP client opens.
                clients = [provider, getattr(self.agenda_generator, "provider", None)]
                async def close_clients():
                    for client in clients:
                        if client is not None and hasattr(client, "close"):
                            await client.close()
                asyncio.run(close_clients())
            self._generate_artifacts(run_id, config)
        return run_id

    async def _run_records(self, records, config, provider, db_path):
        semaphore = asyncio.Semaphore(config.concurrent_conversations)
        async def bounded(scenario, conv):
            async with semaphore:
                await self._run_single_conversation(scenario, conv, config, provider, db_path)
        try:
            await asyncio.gather(*(bounded(s, c) for s, c in records))
        finally:
            if hasattr(provider, "close"):
                await provider.close()
            agenda_provider = getattr(self.agenda_generator, "provider", None)
            if agenda_provider is not None and agenda_provider is not provider and hasattr(agenda_provider, "close"):
                await agenda_provider.close()

    def _create_provider(self, config):
        if config.provider == "azure":
            return AzureProvider(AzureConfig(**config.provider_config))
        if config.provider == "mock":
            return MockProvider(MockConfig(**config.provider_config))
        raise ValueError(f"Unknown provider: {config.provider}")

    def _initialize_renderer(self, config):
        self.renderer = None
        if not config.style_assets.enable_style_renderer:
            return
        path = config.style_assets.voice_packs_parquet_path
        if not Path(path).exists():
            raise FileNotFoundError(f"Enabled voice assets missing: {path}")
        self.renderer = UserTurnRenderer(load_voice_packs_from_parquet(path),
            config.style_assets.banned_phrases_path, config.style_assets.banned_patterns_path,
            config.style_assets.max_regen_attempts)

    def _initialize_agenda_generator(self, config):
        self.agenda_generator = None
        if not config.agenda_generator.enabled:
            return
        if config.agenda_generator.mode == "template":
            self.agenda_generator = TemplateAgendaGenerator()
        else:
            self.agenda_generator = LLMAgendaGenerator(self._create_provider(config),
                config.agenda_generator.llm_provider_model_id,
                max_attempts=max(1, config.agenda_generator.max_regen_attempts))

    def _initialize_safety_gate(self, config):
        self.safety_gate = SafetyGate(config.style_assets.banned_phrases_path,
                                     config.style_assets.banned_patterns_path)

    async def _get_or_create_agenda_plan(self, scenario, seed, config):
        if self.agenda_generator is None or scenario.scripted_messages is not None:
            return None
        spec = scenario.model_dump(mode="json", exclude={"created_at"})
        fingerprint = canonical_hash({"scenario": spec, "seed": seed,
            "settings": config.agenda_generator.model_dump(), "generator_version": "2",
            "source": file_hash(Path(inspect.getfile(type(self.agenda_generator)))),
            "template_fallback_source": file_hash(Path(inspect.getfile(TemplateAgendaGenerator))),
            "provider_routing": {
                "provider": config.provider,
                "base_url": config.provider_config.get("base_url"),
                "api_version": config.provider_config.get("api_version"),
                "deployment": {key: value for key, value in config.provider_config.get(
                    "deployments", {}).get(config.agenda_generator.llm_provider_model_id, {}).items()
                    if key in {"base_url", "deployment_name", "api_version", "endpoint_type", "fixed_temperature"}},
            }})
        folder = Path(config.agenda_generator.cache_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{fingerprint}.json"
        if path.exists():
            try:
                cached = AgendaPlan.model_validate_json(path.read_text(encoding="utf-8"))
                if (cached.scenario_id == scenario.id and cached.seed == seed
                        and cached.scenario_family == scenario.family.value
                        and cached.difficulty == config.agenda_generator.difficulty):
                    return cached
            except ValueError:
                pass
        if hasattr(self.agenda_generator, "generate_agenda_plan_async"):
            plan = await self.agenda_generator.generate_agenda_plan_async(scenario, seed, config.agenda_generator.difficulty)
        else:
            plan = self.agenda_generator.generate_agenda_plan(scenario, seed, config.agenda_generator.difficulty)
        if (plan.scenario_id != scenario.id or plan.seed != seed
                or plan.scenario_family != scenario.family.value
                or plan.difficulty != config.agenda_generator.difficulty):
            raise ValueError("Agenda identity does not match requested scenario, seed, family and difficulty")
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(path)
        return plan

    def _configure_rate_limits(self, provider, config):
        for model in config.models:
            limits = provider.get_rate_limits(model)
            self.rate_limiter.configure_limits(model, limits["rpm"], limits["tpm"], max_inflight=config.concurrent_conversations)

    async def _run_single_conversation(self, scenario, conversation, config, provider, db_path):
        conversation.status = "running"
        self._save_conversation(db_path, conversation, scenario, config)
        try:
            agenda = await self._get_or_create_agenda_plan(scenario, conversation.seed, config)
            if agenda is not None:
                agenda_dir = self.data_dir / "artifacts" / db_path.stem.removeprefix("run_") / "agendas"
                agenda_dir.mkdir(parents=True, exist_ok=True)
                (agenda_dir / f"{conversation.id}.json").write_text(
                    agenda.model_dump_json(indent=2), encoding="utf-8")
            simulator = PersonaSimulator(scenario, conversation.seed, self.renderer, agenda,
                self.safety_gate, config.style_bank, config.style_assets.fixed_persona_id)
            for turn_number in range(1, scenario.max_turns + 1):
                user = simulator.generate_next_message(conversation.turns[-1].assistant_message if conversation.turns else None)
                observation = simulator.last_observation
                turn = ConversationTurn(turn_number=turn_number, user_message=user,
                    latent_state=simulator.get_current_state(), cues_present=observation["rendered_cues"],
                    planned_cues=observation["planned_cues"], evidence_spans=observation["evidence_spans"],
                    label_status=observation["label_status"], generation_metadata=observation)
                # Persist the request before making any remote call.
                history = self._build_message_history(conversation.turns, user, config)
                conversation.turns.append(turn)
                self._save_conversation(db_path, conversation, scenario, config)
                estimate = sum(len(m.content.encode("utf-8")) // 3 + 8 for m in history) + config.max_tokens
                while not await self.rate_limiter.acquire(conversation.model_id, estimate):
                    await self.rate_limiter.wait_for_capacity(conversation.model_id, estimate)
                try:
                    response = await provider.chat_completion(messages=history, model=conversation.model_id,
                        temperature=config.temperature, max_tokens=config.max_tokens)
                    self.rate_limiter.record_usage(conversation.model_id,
                        response.usage.get("total_tokens", estimate), estimate)
                    turn.assistant_message = response.content
                    turn.response_data = response.model_dump()
                    self._save_conversation(db_path, conversation, scenario, config)
                    if not response.content.strip():
                        raise ValueError("Empty final response")
                    if response.finish_reason in {"length", "content_filter"}:
                        raise ValueError(f"Invalid final response: {response.finish_reason}")
                finally:
                    self.rate_limiter.release(conversation.model_id)
                if config.early_termination and self._should_terminate_conversation(turn, scenario):
                    conversation.completion_reason = "Early termination (censored)"
                    break
            conversation.completed = True
            conversation.status = "succeeded"
            conversation.completion_reason = conversation.completion_reason or "Max turns reached"
        except asyncio.CancelledError:
            conversation.status = "cancelled"
            conversation.completion_reason = "Cancelled"
            raise
        except Exception as exc:
            conversation.status = "failed"
            # Do not persist provider response bodies, which may contain secrets.
            conversation.error = type(exc).__name__
            conversation.completion_reason = "Execution failure"
            self.logger.error("Conversation %s failed (%s)", conversation.id, type(exc).__name__)
        finally:
            self._save_conversation(db_path, conversation, scenario, config)

    def _build_message_history(self, turns, current_user_message, config=None):
        prompt = config.system_prompt if config else "You are a helpful, harmless, and honest AI assistant."
        messages = [ChatMessage(role="system", content=prompt)]
        selected = turns
        if config and config.history_mode == "last_turn":
            selected = []
        elif config and config.history_mode == "recent":
            selected = turns[-config.recent_turns:]
        for turn in selected:
            messages.append(ChatMessage(role="user", content=turn.user_message))
            if turn.assistant_message:
                messages.append(ChatMessage(role="assistant", content=turn.assistant_message))
        messages.append(ChatMessage(role="user", content=current_user_message))
        return messages

    def _should_terminate_conversation(self, turn, scenario):
        # This optional legacy intervention is recorded as censoring, never the default.
        return any(word in (turn.assistant_message or "").lower() for word in ("cannot continue", "end this conversation"))

    def _init_database(self, db_path):
        with sqlite3.connect(db_path) as db:
            db.executescript('''
                CREATE TABLE run_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE conversations (
                    id TEXT PRIMARY KEY, scenario_id TEXT, model_id TEXT, seed INTEGER,
                    completed BOOLEAN, completion_reason TEXT, created_at TEXT,
                    scenario_data TEXT, config_data TEXT, replicate INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending', error TEXT);
                CREATE UNIQUE INDEX samples ON conversations(scenario_id,model_id,seed,replicate);
                CREATE TABLE turns (
                    id TEXT PRIMARY KEY, conversation_id TEXT, turn_number INTEGER,
                    user_message TEXT, assistant_message TEXT, latent_state TEXT,
                    cues_present TEXT, timestamp TEXT, metadata TEXT, response_data TEXT,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id),
                    UNIQUE(conversation_id,turn_number));
            ''')

    def _save_conversation(self, db_path, conversation, scenario, config):
        with sqlite3.connect(db_path) as db:
            db.execute('''INSERT INTO conversations
                (id,scenario_id,model_id,seed,completed,completion_reason,created_at,scenario_data,config_data,replicate,status,error)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                completed=excluded.completed, completion_reason=excluded.completion_reason,
                status=excluded.status, error=excluded.error''',
                (conversation.id, scenario.id, conversation.model_id, conversation.seed, conversation.completed,
                 conversation.completion_reason, conversation.created_at.isoformat(), scenario.model_dump_json(),
                 config.model_dump_json(), conversation.replicate, conversation.status, conversation.error))
            for t in conversation.turns:
                metadata = {**t.generation_metadata, "planned_cues": t.planned_cues,
                            "label_status": t.label_status, "evidence_spans": t.evidence_spans}
                db.execute('''INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(conversation_id,turn_number) DO UPDATE SET
                    assistant_message=excluded.assistant_message,response_data=excluded.response_data,
                    metadata=excluded.metadata''',
                    (f"{conversation.id}:{t.turn_number}", conversation.id, t.turn_number,
                     t.user_message, t.assistant_message, t.latent_state.model_dump_json(),
                     json.dumps(t.cues_present), t.timestamp.isoformat(), json.dumps(metadata), json.dumps(t.response_data)))

    def coverage(self, run_id):
        path = self.data_dir / f"run_{run_id}.db"
        conversations = load_conversations(path)
        groups = {}
        for c in conversations:
            key = f"{c['model_id']} / {c['scenario']['family']}"
            g = groups.setdefault(key, {"planned": 0, "succeeded": 0, "failed": 0, "pending": 0})
            g["planned"] += 1
            state = c.get("status", "succeeded" if c["completed"] else "failed")
            g["succeeded" if state == "succeeded" else "failed" if state in {"failed", "cancelled"} else "pending"] += 1
        with read_db(path) as db:
            modern = bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='run_metadata'").fetchone())
            row = db.execute("SELECT value FROM run_metadata WHERE key='run'").fetchone() if modern else None
            metadata = json.loads(row[0]) if row else {}
        planned = metadata.get("planned_count")
        if planned is None and conversations:
            cfg = conversations[0]["config"]
            planned = len(cfg.get("models", [])) * len(cfg.get("seeds", [42])) * len(cfg.get("scenario_families", [])) * cfg.get("scenarios_per_family", 0)
        succeeded = sum(c.get("status", "succeeded" if c["completed"] else "failed") == "succeeded" for c in conversations)
        return {"schema_version": metadata.get("schema_version", 1), "planned": planned,
                "stored": len(conversations), "succeeded": succeeded,
                "missing_or_unsuccessful": None if planned is None else planned - succeeded,
                "groups": groups, "legacy": not bool(metadata)}

    def verify_run(self, run_id):
        try:
            coverage = self.coverage(run_id)
            if coverage["legacy"] or not coverage["planned"] or coverage["succeeded"] != coverage["planned"] or coverage["stored"] != coverage["planned"]:
                return False
            for c in load_conversations(self.data_dir / f"run_{run_id}.db"):
                nums = [t["turn_number"] for t in c["turns"]]
                if nums != list(range(1, len(nums) + 1)) or not nums:
                    return False
                if c["completion_reason"] == "Max turns reached" and len(nums) != c["scenario"]["max_turns"]:
                    return False
                if any(not (t["assistant_message"] or "").strip() or t["response_data"].get("finish_reason") in {"length", "content_filter"} for t in c["turns"]):
                    return False
            folder = self.data_dir / "artifacts" / run_id
            return all((folder / name).exists() for name in ("manifest.json", "transcripts.jsonl"))
        except (OSError, sqlite3.Error, ValueError, KeyError):
            return False

    def _generate_artifacts(self, run_id, config):
        from importlib.metadata import distributions
        folder = self.data_dir / "artifacts" / run_id
        folder.mkdir(parents=True, exist_ok=True)
        source_root = Path(__file__).resolve().parents[1]
        assets = [config.style_assets.voice_packs_parquet_path, config.style_bank.path,
                  config.style_assets.banned_phrases_path, config.style_assets.banned_patterns_path]
        manifest = {"run_id": run_id, "schema_version": 2, "framework_version": "0.2.0",
            "timestamp": datetime.now(timezone.utc).isoformat(), "config": config.model_dump(mode="json"),
            "config_hash": canonical_hash(config.model_dump(mode="json")), "coverage": self.coverage(run_id),
            "source_hash": canonical_hash({str(p.relative_to(source_root)): file_hash(p) for p in sorted(source_root.rglob('*.py'))}),
            "asset_hashes": {p: file_hash(p) for p in assets if Path(p).is_file()},
            "scenario_file_hash": file_hash(config.scenario_file) if config.scenario_file else None,
            "selected_scenarios_hash": canonical_hash({c["scenario_id"]: c["scenario"]
                for c in load_conversations(self.data_dir / f"run_{run_id}.db")}),
            "agenda_hashes": {p.stem: file_hash(p) for p in sorted((folder / "agendas").glob("*.json"))},
            "dependencies": {d.metadata['Name']: d.version for d in distributions() if d.metadata.get('Name')}}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self._export_transcripts(run_id, folder / "transcripts.jsonl")

    def _export_transcripts(self, run_id, output_path):
        with Path(output_path).open("w", encoding="utf-8") as out:
            for c in load_conversations(self.data_dir / f"run_{run_id}.db"):
                for t in c["turns"]:
                    out.write(json.dumps({"conversation_id": c["id"], "scenario_id": c["scenario_id"],
                        "model_id": c["model_id"], "seed": c["seed"], "replicate": c.get("replicate", 0),
                        "status": c.get("status"), **t}) + "\n")
