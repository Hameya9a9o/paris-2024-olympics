"""Static reference tables: NOC code -> (ISO-3, continent) and venue coordinates.

Neither is part of the Kaggle dataset, so they are maintained here by hand.
Venue coordinates are approximate (about street level).
"""
import unicodedata

_BY_CONTINENT = {
    "Africa": "ALG:DZA ANG:AGO BEN:BEN BOT:BWA BUR:BFA BDI:BDI CMR:CMR CPV:CPV CAF:CAF CHA:TCD COM:COM CGO:COG "
              "COD:COD CIV:CIV DJI:DJI EGY:EGY GEQ:GNQ ERI:ERI SWZ:SWZ ETH:ETH GAB:GAB GAM:GMB GHA:GHA GUI:GIN "
              "GBS:GNB KEN:KEN LES:LSO LBR:LBR LBA:LBY MAD:MDG MAW:MWI MLI:MLI MTN:MRT MRI:MUS MAR:MAR MOZ:MOZ "
              "NAM:NAM NIG:NER NGR:NGA RWA:RWA STP:STP SEN:SEN SEY:SYC SLE:SLE SOM:SOM RSA:ZAF SSD:SSD SUD:SDN "
              "TAN:TZA TOG:TGO TUN:TUN UGA:UGA ZAM:ZMB ZIM:ZWE",
    "Asia": "AFG:AFG BRN:BHR BAN:BGD BHU:BTN BRU:BRN CAM:KHM CHN:CHN PRK:PRK HKG:HKG IND:IND INA:IDN IRI:IRN "
            "IRQ:IRQ JPN:JPN JOR:JOR KAZ:KAZ KOR:KOR KUW:KWT KGZ:KGZ LAO:LAO LBN:LBN MAS:MYS MDV:MDV MGL:MNG "
            "MYA:MMR NEP:NPL OMA:OMN PAK:PAK PLE:PSE PHI:PHL QAT:QAT KSA:SAU SGP:SGP SRI:LKA SYR:SYR TPE:TWN "
            "TJK:TJK THA:THA TLS:TLS TKM:TKM UAE:ARE UZB:UZB VIE:VNM YEM:YEM",
    "Europe": "ALB:ALB AND:AND ARM:ARM AUT:AUT AZE:AZE BEL:BEL BIH:BIH BUL:BGR CRO:HRV CYP:CYP CZE:CZE DEN:DNK "
              "EST:EST FIN:FIN FRA:FRA GEO:GEO GER:DEU GBR:GBR GRE:GRC HUN:HUN ISL:ISL IRL:IRL ISR:ISR ITA:ITA "
              "KOS:XKX LAT:LVA LIE:LIE LTU:LTU LUX:LUX MLT:MLT MDA:MDA MON:MCO MNE:MNE NED:NLD MKD:MKD NOR:NOR "
              "POL:POL POR:PRT ROU:ROU SMR:SMR SRB:SRB SVK:SVK SLO:SVN ESP:ESP SWE:SWE SUI:CHE TUR:TUR UKR:UKR",
    "North America": "ANT:ATG ARU:ABW BAH:BHS BAR:BRB BIZ:BLZ BER:BMU IVB:VGB CAN:CAN CAY:CYM CRC:CRI CUB:CUB "
                     "DMA:DMA DOM:DOM ESA:SLV GRN:GRD GUA:GTM HAI:HTI HON:HND JAM:JAM MEX:MEX NCA:NIC PAN:PAN "
                     "PUR:PRI SKN:KNA LCA:LCA VIN:VCT TTO:TTO USA:USA ISV:VIR",
    "South America": "ARG:ARG BOL:BOL BRA:BRA CHI:CHL COL:COL ECU:ECU GUY:GUY PAR:PRY PER:PER SUR:SUR URU:URY VEN:VEN",
    "Oceania": "ASA:ASM AUS:AUS COK:COK FIJ:FJI GUM:GUM KIR:KIR MHL:MHL FSM:FSM NRU:NRU NZL:NZL PLW:PLW PNG:PNG "
               "SAM:WSM SOL:SLB TGA:TON TUV:TUV VAN:VUT",
}
NOC = {p.split(":")[0]: (p.split(":")[1], cont) for cont, s in _BY_CONTINENT.items() for p in s.split()}
NEUTRAL = "Neutral / Refugee"  # AIN, EOR


def iso3(noc):
    return NOC.get(noc, (None, NEUTRAL))[0]


def continent(noc):
    return NOC.get(noc, (None, NEUTRAL))[1]


# keyword found in the normalised venue name -> (lat, lon); first match wins
_VENUES = [
    ("aquatics centre", 48.9238, 2.3553), ("bercy", 48.8386, 2.3785), ("bordeaux", 44.8973, -0.5615),
    ("champ de mars", 48.8530, 2.3025), ("chateau de versailles", 48.8140, 2.0830), ("versailles", 48.8140, 2.0830),
    ("chateauroux", 46.8220, 1.7570), ("concorde", 48.8656, 2.3212), ("eiffel", 48.8561, 2.2978),
    ("elancourt", 48.7920, 1.9660), ("geoffroy", 45.4608, 4.3903), ("grand palais", 48.8661, 2.3125),
    ("hotel de ville", 48.8565, 2.3525), ("invalides", 48.8600, 2.3130), ("la beaujoire", 47.2556, -1.5247),
    ("la defense", 48.8957, 2.2294), ("bourget", 48.9440, 2.4260), ("golf", 48.7540, 2.0750),
    ("lyon", 45.7653, 4.9820), ("marina", 43.2680, 5.3710), ("marseille", 43.2698, 5.3959), ("nice", 43.7051, 7.1926),
    ("north paris", 48.9720, 2.5160), ("villepinte", 48.9720, 2.5160), ("parc des princes", 48.8414, 2.2530),
    ("la chapelle", 48.8995, 2.3600), ("pierre mauroy", 50.6119, 3.1305), ("alexandre iii", 48.8639, 2.3136),
    ("roland", 48.8470, 2.2490), ("bmx", 48.7880, 2.0340), ("velodrome", 48.7884, 2.0349),
    ("south paris", 48.8300, 2.2890), ("stade de france", 48.9245, 2.3602), ("teahupo", -17.8470, -149.2670),
    ("trocadero", 48.8616, 2.2893), ("vaires", 48.8640, 2.6350), ("nautical", 48.8640, 2.6350), ("yves", 48.9290, 2.2480),
    ("nantes", 47.2556, -1.5247), ("lille", 50.6119, 3.1305), ("saint etienne", 45.4608, 4.3903),
]


def normalise(text):
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).lower().replace("’", "'").replace("-", " ")


def venue_coords(name):
    """(lat, lon); venues.csv and schedules.csv spell some venues differently but get the same point."""
    n = normalise(name)
    return next(((lat, lon) for key, lat, lon in _VENUES if key in n), (None, None))
