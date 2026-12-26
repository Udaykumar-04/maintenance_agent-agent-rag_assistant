from task1_maintenance_agent import database
from task1_maintenance_agent.agent import process_complaint


def test_sql_injection_text_is_stored_as_plain_text():
    attack = "bearing noise'); DROP TABLE complaints;--"
    process_complaint(attack)
    process_complaint("Fuse blown.")
    rows = database.history()
    assert [r["complaint"] for r in rows] == ["Fuse blown.", attack]
