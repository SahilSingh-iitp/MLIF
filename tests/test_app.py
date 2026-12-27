from streamlit.testing.v1 import AppTest
def test_app():
    app=AppTest.from_file("../app/main.py",default_timeout=120).run()
    assert not app.exception
    for page in ["01_Participant_Profile","02_Biomarker_Analysis","04_Research_Report","05_Engine","06_Explain"]:
        app.switch_page("pages/"+page+".py").run()
        assert not app.exception
