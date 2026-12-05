"""Integration tests for the OSM parking area generator."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

NETWORK = """<net version="1.16">
    <location netOffset="0,0" convBoundary="0,0,300,300"
        origBoundary="0,0,0.003,0.003" projParameter="+proj=merc +datum=WGS84 +units=m"/>
    <edge id="street" from="start" to="end" priority="1">
        <lane id="street_0" index="0" speed="13.89" length="300" shape="0,0 300,0"/>
    </edge>
    <junction id="start" type="dead_end" x="0" y="0" incLanes="" intLanes=""/>
    <junction id="end" type="dead_end" x="300" y="0" incLanes="street_0" intLanes=""/>
</net>"""

OSM = """<osm version="0.6">
    <node id="1" lat="0.0001" lon="0.0003">
        <tag k="amenity" v="parking"/><tag k="capacity" v="3"/>
    </node>
    <node id="2" lat="0.0001" lon="0.0005"/>
    <node id="3" lat="0.0001" lon="0.0015"/>
    <node id="4" lat="0.0002" lon="0.0015"/>
    <node id="5" lat="0.0002" lon="0.0005"/>
    <way id="1">
        <nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="5"/><nd ref="2"/>
        <tag k="amenity" v="parking"/><tag k="capacity" v="12"/>
    </way>
    <way id="6">
        <nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="2"/>
        <tag k="amenity" v="motorcycle_parking"/>
    </way>
    <way id="7">
        <nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="2"/>
        <tag k="highway" v="service"/><tag k="service" v="parking_aisle"/>
    </way>
    <way id="8">
        <nd ref="2"/><nd ref="3"/><nd ref="4"/>
        <tag k="amenity" v="parking"/>
    </way>
    <way id="9">
        <nd ref="2"/><nd ref="3"/><nd ref="99"/><nd ref="2"/>
        <tag k="amenity" v="parking"/>
    </way>
    <way id="10">
        <nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="2"/>
        <tag k="amenity" v="parking"/><tag k="area" v="no"/>
    </way>
</osm>"""


@unittest.skipUnless(os.environ.get("SUMO_HOME"), "requires the SUMO tools")
class ParkingAreaTest(unittest.TestCase):
    """Exercise the standalone generator with a compact mapped area."""

    def test_parking_nodes_and_closed_parking_ways(self):
        """Keep node IDs and capacities, and assign parking ways to a nearby lane."""
        script = Path(__file__).resolve().parents[1] / "generateParkingAreasFromOSM.py"
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            osm = directory / "input.osm"
            network = directory / "network.net.xml"
            output = directory / "parking.add.xml"
            osm.write_text(OSM, encoding="utf-8")
            network.write_text(NETWORK, encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--osm",
                    str(osm),
                    "--net",
                    str(network),
                    "--out",
                    str(output),
                    "--default-capacity",
                    "17",
                ],
                check=True,
                timeout=30,
            )
            parking = {
                row.attrib["id"]: row.attrib
                for row in ElementTree.parse(output).getroot().findall("parkingArea")
            }

        self.assertEqual(set(parking), {"1", "way-1", "way-6"})
        self.assertEqual(parking["1"]["roadsideCapacity"], "3")
        self.assertEqual(parking["way-1"]["roadsideCapacity"], "12")
        self.assertEqual(parking["way-6"]["roadsideCapacity"], "17")
        self.assertEqual(parking["way-1"]["lane"], "street_0")
        self.assertAlmostEqual(float(parking["way-1"]["startPos"]), 106.32, places=2)
