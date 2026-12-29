"""Shared prior-use screen for whole-volume and prospective Round 3 intake.

A matching name can trigger exclusion. A non-match cannot establish independence.
Keep the actual person, image and institution crosswalks with a reviewed custodian.
"""
import unicodedata


HISTORICAL_FAMILIES = frozenset({
    "besga", "openneuro_ds007561", "legacy_augmented_jpeg", "harvard_dataverse_29352",
    "dataverse_29352", "dvn_29352", "harvard_29352", "mascali_2015", "alzaset",
    "oasis_1_jpeg", "mendeley_mirror", "legacy_four_class",
})
_PREVIOUS = ('besga','3935636','dataverse29352','dvn29352','harvard29352','ds007561','ds004712',
      'ds003592','mendeley','alzaset','oasisjpeg','oasis1jpeg',
      'ds007857','ds004173','ds004332','ds004856','ds004711','ds005123','ds004718',
      'onharmony','michiganneuraldistinctiveness','mrart','dallaslifespan',
      'agerisk','lpphk','lepetitprincehongkong','socialrewardandnonsocialrewardprocessing',
      'dcmqage','dcmqaphilipsenh','dfspspiritsub01','22697454','icbm152','mni152',
      'brainlat','redlat','syn51549340','s41597023028068','pt010brainlat',
      'cobralab','winterburnatlas','5atlassubcortical','sdata2018107','neuroimage201302003',
      '26075713','s41597025045869','bmcbr','beijingmricenterforbrainresearch',
      'apaireddatasetofmultimodalmriat3teslaand7tesla')

def source_form(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Require a canonical nonempty source identifier")
    chars = unicodedata.normalize("NFKC", value).casefold()
    key = "".join(ch for ch in chars if ch.isalnum())
    if not key:
        raise ValueError("Unresolvable source")
    return key


USED = tuple(sorted(set(_PREVIOUS) | {source_form(k) for k in HISTORICAL_FAMILIES}))


def history(name):
    """Check provider, mirror and family identifiers, independently of filenames."""
    key = source_form(name)
    return key == "29352" or any(old in key for old in USED)


def unavailable_for_external(source):
    """Fail closed on unnamed sources and check every supplied source alias."""
    if not isinstance(source, dict):
        return True
    aliases = source.get("aliases", [])
    if not isinstance(aliases, list):
        return True
    try:
        return any(history(v) for v in [source.get("source_id"), source.get("source_family_id"), *aliases])
    except ValueError:
        return True
