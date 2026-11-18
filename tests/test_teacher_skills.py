"""Check reusable scene defaults and independent HTML acceptance."""

import subprocess
from pathlib import Path

import pytest

from src import slide_validation
from src.scenario_skills import ScenarioSkill, SkillCatalog, SkillConfigError


DECK = """<!doctype html><html><body>
<section data-slide>Volunteer orientation</section>
<section data-slide hidden>First shift and contact details</section>
<button data-slide-prev type="button">Previous</button>
<button data-slide-next type="button">Next</button>
<script>
const slides = document.querySelectorAll('[data-slide]');
let current = 0;
function advance(offset) {
  current = (current + offset + slides.length) % slides.length;
  slides.forEach((slide, index) => { slide.hidden = index !== current; });
}
document.querySelector('[data-slide-prev]').onclick = () => advance(-1);
document.querySelector('[data-slide-next]').onclick = () => advance(1);
</script></body></html>"""


@pytest.mark.parametrize(("scene", "skill_id", "role"), [
    ("software", "software_delivery", "agent:lead"),
    ("newsroom", "newsroom_reporting", "agent:chief_editor"),
    ("fund", "fund_proposal", "agent:fund_manager"),
])
def test_scenario_provides_a_configured_default_without_locking_the_request(scene, skill_id, role):
    catalog = SkillCatalog.from_directory()
    skill = catalog.select_plan({}, scene=scene)
    assert skill.id == skill_id and skill.requires_artifact
    assert "Role instructions:" in skill.context_for(role)
    assert "Role instructions:" not in skill.context_for("agent:planner", include_role=False)
    assert ScenarioSkill.from_dict(skill.to_dict()).to_dict() == skill.to_dict()
    assert f"default is {skill_id}" in catalog.planner_context(scene=scene, coordinator_id=role)
    assert catalog.select_plan({"skill": "general"}, scene=scene).id == "general"


@pytest.mark.parametrize("scene", ["fund", "newsroom", "library_orientation"])
def test_html_delivery_is_available_to_any_group_without_changing_other_formats(scene):
    catalog = SkillCatalog.from_directory()
    skill = catalog.select_plan({"skill": "html_slides"}, scene=scene)
    assert skill.id == "html_slides"
    assert skill.output_kind == "html_slides"
    assert skill.accepts_artifact_path("deck.HTML")
    assert not skill.accepts_artifact_path("notes.md")
    assert "html_slides (Browser slide deck)" in catalog.planner_context(scene=scene)
    assert catalog.select_plan({"skill": "fund_html_slides"}, scene=scene) == skill
    with pytest.raises(SkillConfigError, match="Unknown requested skill"):
        catalog.select_plan({"skill": "unconfigured_slides"}, scene=scene)


def test_normal_software_and_document_deliverables_have_distinct_minimum_formats():
    catalog = SkillCatalog.from_directory()
    software = catalog.select_plan({}, scene="software")
    newsroom = catalog.select_plan({}, scene="newsroom")
    assert software.accepts_artifact_path("app.py")
    assert software.accepts_artifact_path("index.html")
    assert not software.accepts_artifact_path("data.json")
    assert not software.accepts_artifact_path("spec.md")
    assert newsroom.accepts_artifact_path("report.md")
    assert not newsroom.accepts_artifact_path("report.html")


def test_slide_structure_requires_a_real_multi_slide_document_and_controls():
    assert slide_validation.inspect_html_slides(DECK) == {"status": "passed", "slide_count": 2, "issues": []}
    for source in ("a prose-only answer", DECK.replace("data-slide-next type", "type"),
                   DECK.replace("First shift and contact details", "  "), DECK + '<script src="deck.js"></script>'):
        assert slide_validation.inspect_html_slides(source)["status"] == "failed"


def test_static_pass_is_distinct_from_a_browser_pass(tmp_path: Path, monkeypatch):
    path = tmp_path / "slides.html"
    path.write_text(DECK, encoding="utf-8")
    for browser_status in ("failed", "passed", "unverified"):
        monkeypatch.setattr(slide_validation, "_browser_result", lambda content, count: {"status": browser_status})
        result = slide_validation.verify_html_slides(path)
        assert result["structure"]["status"] == "passed"
        assert result["status"] == browser_status
    wrong = tmp_path / "slides.txt"
    wrong.write_text(DECK, encoding="utf-8")
    assert slide_validation.verify_html_slides(wrong)["status"] == "failed"


def test_a_blocked_browser_worker_records_unverified(tmp_path: Path, monkeypatch):
    path = tmp_path / "slides.html"
    path.write_text(DECK, encoding="utf-8")

    def blocked(command, *, timeout, **kwargs):
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(slide_validation.subprocess, "run", blocked)
    result = slide_validation.verify_html_slides(path)
    assert result["structure"]["status"] == "passed"
    assert result["status"] == "unverified"
    assert "did not finish" in result["browser"]["detail"]
