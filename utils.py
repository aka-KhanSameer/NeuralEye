# utils.py
import wikipedia

def get_animal_info(name):
    try:
        return wikipedia.summary(name, sentences=2)
    except:
        return "No additional information found on Wikipedia."
