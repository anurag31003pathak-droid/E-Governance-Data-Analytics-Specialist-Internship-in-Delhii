"""Canonical reference metadata for Delhi Municipal Corporation IT Cell simulation."""

from __future__ import annotations

from typing import Dict, List, Tuple

DISTRICTS: List[Dict[str, object]] = [
    {"district": "Central Delhi", "code": "CEN", "demand_weight": 1.05, "tat_mult": 0.95, "growth_2025": 1.04},
    {"district": "East Delhi", "code": "EST", "demand_weight": 1.15, "tat_mult": 1.08, "growth_2025": 1.10},
    {"district": "New Delhi", "code": "NDL", "demand_weight": 0.72, "tat_mult": 0.80, "growth_2025": 1.03},
    {"district": "North Delhi", "code": "NTH", "demand_weight": 0.95, "tat_mult": 1.05, "growth_2025": 1.06},
    {"district": "North East Delhi", "code": "NED", "demand_weight": 1.10, "tat_mult": 1.28, "growth_2025": 1.22},
    {"district": "North West Delhi", "code": "NWD", "demand_weight": 1.32, "tat_mult": 1.18, "growth_2025": 1.18},
    {"district": "Shahdara", "code": "SHD", "demand_weight": 1.08, "tat_mult": 1.24, "growth_2025": 1.20},
    {"district": "South Delhi", "code": "STH", "demand_weight": 1.28, "tat_mult": 0.86, "growth_2025": 1.07},
    {"district": "South East Delhi", "code": "SED", "demand_weight": 1.12, "tat_mult": 0.94, "growth_2025": 1.09},
    {"district": "South West Delhi", "code": "SWD", "demand_weight": 1.20, "tat_mult": 1.12, "growth_2025": 1.16},
    {"district": "West Delhi", "code": "WST", "demand_weight": 1.25, "tat_mult": 0.98, "growth_2025": 1.08},
]

# 6 Departments x 3 Service Types = 18 Services
SERVICES: List[Dict[str, object]] = [
    # Revenue & Property Tax
    {
        "service_type": "Property Tax Assessment",
        "service_code": "SRV-REV-01",
        "department": "Revenue & Property Tax",
        "sla_days": 15,
        "base_tat": 9.5,
        "demand_weight": 1.65,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.08,
        "pending_prob": 0.06,
        "seasonality": "q1_q4",
    },
    {
        "service_type": "Property Mutation Request",
        "service_code": "SRV-REV-02",
        "department": "Revenue & Property Tax",
        "sla_days": 30,
        "base_tat": 26.0,
        "demand_weight": 0.85,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.16,
        "pending_prob": 0.14,
        "seasonality": "flat",
    },
    {
        "service_type": "Tax Exemption & Rebate",
        "service_code": "SRV-REV-03",
        "department": "Revenue & Property Tax",
        "sla_days": 21,
        "base_tat": 14.0,
        "demand_weight": 0.50,
        "priority": "Medium",
        "value_weight": 2.0,
        "grievance_prob": 0.09,
        "pending_prob": 0.08,
        "seasonality": "q1_q4",
    },
    # Civic Health & Sanitation
    {
        "service_type": "Sanitation & Waste Complaint",
        "service_code": "SRV-HLT-01",
        "department": "Civic Health & Sanitation",
        "sla_days": 3,
        "base_tat": 2.4,
        "demand_weight": 1.90,
        "priority": "Critical",
        "value_weight": 4.0,
        "grievance_prob": 0.11,
        "pending_prob": 0.05,
        "seasonality": "monsoon",
    },
    {
        "service_type": "Vector Control & Fogging",
        "service_code": "SRV-HLT-02",
        "department": "Civic Health & Sanitation",
        "sla_days": 5,
        "base_tat": 4.2,
        "demand_weight": 1.05,
        "priority": "Critical",
        "value_weight": 4.0,
        "grievance_prob": 0.10,
        "pending_prob": 0.06,
        "seasonality": "monsoon",
    },
    {
        "service_type": "Food Hygiene Inspection",
        "service_code": "SRV-HLT-03",
        "department": "Civic Health & Sanitation",
        "sla_days": 14,
        "base_tat": 11.5,
        "demand_weight": 0.45,
        "priority": "Medium",
        "value_weight": 2.0,
        "grievance_prob": 0.07,
        "pending_prob": 0.07,
        "seasonality": "summer",
    },
    # Engineering & Infrastructure
    {
        "service_type": "Streetlight & Electrical Repair",
        "service_code": "SRV-ENG-01",
        "department": "Engineering & Infrastructure",
        "sla_days": 5,
        "base_tat": 4.1,
        "demand_weight": 1.55,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.10,
        "pending_prob": 0.07,
        "seasonality": "monsoon",
    },
    {
        "service_type": "Drainage & Desilting Request",
        "service_code": "SRV-ENG-02",
        "department": "Engineering & Infrastructure",
        "sla_days": 7,
        "base_tat": 7.6,
        "demand_weight": 1.25,
        "priority": "Critical",
        "value_weight": 4.0,
        "grievance_prob": 0.18,
        "pending_prob": 0.13,
        "seasonality": "monsoon",
    },
    {
        "service_type": "Road Pothole & Patchwork",
        "service_code": "SRV-ENG-03",
        "department": "Engineering & Infrastructure",
        "sla_days": 10,
        "base_tat": 11.2,
        "demand_weight": 1.15,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.19,
        "pending_prob": 0.15,
        "seasonality": "monsoon",
    },
    # Town Planning & Building
    {
        "service_type": "Building Plan Approval",
        "service_code": "SRV-TPB-01",
        "department": "Town Planning & Building",
        "sla_days": 45,
        "base_tat": 43.0,
        "demand_weight": 0.65,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.22,
        "pending_prob": 0.20,
        "seasonality": "flat",
    },
    {
        "service_type": "Completion & Occupancy Certificate",
        "service_code": "SRV-TPB-02",
        "department": "Town Planning & Building",
        "sla_days": 30,
        "base_tat": 29.0,
        "demand_weight": 0.48,
        "priority": "Medium",
        "value_weight": 2.0,
        "grievance_prob": 0.18,
        "pending_prob": 0.17,
        "seasonality": "flat",
    },
    {
        "service_type": "Encroachment & Demolition Report",
        "service_code": "SRV-TPB-03",
        "department": "Town Planning & Building",
        "sla_days": 15,
        "base_tat": 18.5,
        "demand_weight": 0.72,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.24,
        "pending_prob": 0.21,
        "seasonality": "summer",
    },
    # Licensing & Trade
    {
        "service_type": "General Trade License",
        "service_code": "SRV-LIC-01",
        "department": "Licensing & Trade",
        "sla_days": 15,
        "base_tat": 12.0,
        "demand_weight": 1.10,
        "priority": "High",
        "value_weight": 3.0,
        "grievance_prob": 0.11,
        "pending_prob": 0.09,
        "seasonality": "q1_q4",
    },
    {
        "service_type": "Health & Factory License",
        "service_code": "SRV-LIC-02",
        "department": "Licensing & Trade",
        "sla_days": 21,
        "base_tat": 19.5,
        "demand_weight": 0.60,
        "priority": "Medium",
        "value_weight": 2.0,
        "grievance_prob": 0.13,
        "pending_prob": 0.12,
        "seasonality": "q1_q4",
    },
    {
        "service_type": "Outdoor Advertisement Permit",
        "service_code": "SRV-LIC-03",
        "department": "Licensing & Trade",
        "sla_days": 15,
        "base_tat": 13.0,
        "demand_weight": 0.35,
        "priority": "Standard",
        "value_weight": 1.0,
        "grievance_prob": 0.08,
        "pending_prob": 0.08,
        "seasonality": "flat",
    },
    # Citizen Certificates & Welfare
    {
        "service_type": "Birth & Death Certificate",
        "service_code": "SRV-CCW-01",
        "department": "Citizen Certificates & Welfare",
        "sla_days": 7,
        "base_tat": 4.5,
        "demand_weight": 1.85,
        "priority": "Critical",
        "value_weight": 4.0,
        "grievance_prob": 0.05,
        "pending_prob": 0.04,
        "seasonality": "flat",
    },
    {
        "service_type": "Senior Citizen & Disability Welfare",
        "service_code": "SRV-CCW-02",
        "department": "Citizen Certificates & Welfare",
        "sla_days": 15,
        "base_tat": 11.0,
        "demand_weight": 0.90,
        "priority": "Critical",
        "value_weight": 4.0,
        "grievance_prob": 0.09,
        "pending_prob": 0.08,
        "seasonality": "q1_q4",
    },
    {
        "service_type": "Community Hall & Park Booking",
        "service_code": "SRV-CCW-03",
        "department": "Citizen Certificates & Welfare",
        "sla_days": 3,
        "base_tat": 1.8,
        "demand_weight": 0.58,
        "priority": "Standard",
        "value_weight": 1.0,
        "grievance_prob": 0.04,
        "pending_prob": 0.03,
        "seasonality": "winter_wedding",
    },
]

# Legacy pre-July 2024 office code crosswalk (reorganization mid-2024)
LEGACY_OFFICE_CODE_MAP: Dict[str, str] = {
    "MCD-OLD-01": "OFF-CEN-01",
    "MCD-OLD-02": "OFF-EST-02",
    "MCD-OLD-03": "OFF-NTH-03",
    "MCD-OLD-04": "OFF-STH-01",
    "MCD-OLD-05": "OFF-WST-02",
}

# Canonical office profile tiers (3 offices per district = 33 offices)
# Tier 01: Digitized Flagship Hub (faster TAT, higher volume, better grievance closure)
# Tier 02: Balanced Zonal Office (moderate volume & TAT)
# Tier 03: Overloaded / Legacy Office (higher TAT, higher backlog & SLA breach)
OFFICE_TIER_PROFILES: Dict[str, Tuple[float, float, float, float]] = {
    # suffix: (volume_mult, tat_mult, pending_mult, grievance_close_prob)
    "01": (1.28, 0.78, 0.72, 0.90),
    "02": (1.00, 1.00, 1.00, 0.80),
    "03": (0.82, 1.34, 1.42, 0.65),
}


def build_office_registry() -> List[Dict[str, object]]:
    """Return the 33 canonical zonal offices (3 per Delhi district)."""
    offices: List[Dict[str, object]] = []
    for d in DISTRICTS:
        for suffix, (vol_m, tat_m, pend_m, gclose) in OFFICE_TIER_PROFILES.items():
            offices.append(
                {
                    "office_code": f"OFF-{d['code']}-{suffix}",
                    "district": d["district"],
                    "district_code": d["code"],
                    "office_tier": suffix,
                    "volume_mult": float(d["demand_weight"]) * vol_m,
                    "tat_mult": float(d["tat_mult"]) * tat_m,
                    "pending_mult": pend_m,
                    "grievance_close_prob": gclose,
                    "growth_2025": float(d["growth_2025"]),
                }
            )
    return offices
