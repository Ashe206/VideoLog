# zones/geometry.py
from shapely.geometry import Polygon, Point

def is_in_zone(bbox, zone_coordinates):
    """
    Checks if a target's bounding box is inside a polygon zone.
    Uses the bottom-center of the bbox ((x1 + x2) / 2, y2) representing feet placement.
    
    zone_coordinates: List of (x, y) tuples forming the polygon outline.
    """
    if not zone_coordinates or len(zone_coordinates) < 3:
        return False
        
    x1, y1, x2, y2 = bbox
    
    # Calculate feet on the ground coordinate
    feet_x = (x1 + x2) / 2.0
    feet_y = y2
    
    # Create geometric instances
    polygon = Polygon(zone_coordinates)
    point = Point(feet_x, feet_y)
    
    # Return true if point falls within polygon bounds
    return polygon.contains(point)