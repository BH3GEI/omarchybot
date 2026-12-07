"""Kiwi geometry from deployed A driver; shared explicit protocol for both robots."""
import math
ANGLES={7:300,8:180,9:60}
def encode_speed(rate):
    n=abs(int(rate));return n|0x8000 if rate<0 else n
def decode_speed(raw):return -(raw&0x7fff) if raw&0x8000 else raw&0x7fff
def wheel_tick_rates(vx,vy,wz,ids):
    return {i:(-math.sin(math.radians(ANGLES[i]))*vx+math.cos(math.radians(ANGLES[i]))*vy)*13350+wz*1660 for i in ids}
def body_velocity_from_ticks(t):
    return (sum(-math.sin(math.radians(ANGLES[i]))*t[i] for i in t)/1.5/13350,sum(math.cos(math.radians(ANGLES[i]))*t[i] for i in t)/1.5/13350,sum(t.values())/3/1660)
