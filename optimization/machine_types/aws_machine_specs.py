# https://instances.vantage.sh/ (01.02.2023)
class AWSCpuType:
    ORDER = ["C3", "C4", "M3", "M4", "R3", "R4"]
    """
    aws cpu type
    """
    C3L = "C3"
    C4L = "C4"
    M3L = "M3"
    M4L = "M4"
    R3L = "R3"
    R4L = "R4"
    C3XL = "C3"
    C4XL = "C4"
    M3XL = "M3"
    M4XL = "M4"
    R3XL = "R3"
    R4XL = "R4"
    C3XXL = "C3"
    C4XXL = "C4"
    M3XXL = "M3"
    M4XXL = "M4"
    R3XXL = "R3"
    R4XXL = "R4"


class AWSCoreCount:
    ORDER = [2.0, 4.0, 8.0]
    """
    aws core count
    """
    C3L = 2.0
    C4L = 2.0
    M3L = 2.0
    M4L = 2.0
    R3L = 2.0
    R4L = 2.0
    C3XL = 4.0
    C4XL = 4.0
    M3XL = 4.0
    M4XL = 4.0
    R3XL = 4.0
    R4XL = 4.0
    C3XXL = 8.0
    C4XXL = 8.0
    M3XXL = 8.0
    M4XXL = 8.0
    R3XXL = 8.0
    R4XXL = 8.0


class AWSCpuSpeedPerCore:
    ORDER = [2.3, 2.4, 2.5, 2.8, 2.9]
    """
    aws CPU Speed per core
    """
    C3L = 2.8
    C4L = 2.9
    M3L = 2.5
    M4L = 2.4
    R3L = 2.5
    R4L = 2.3
    C3XL = 2.8
    C4XL = 2.9
    M3XL = 2.5
    M4XL = 2.4
    R3XL = 2.5
    R4XL = 2.3
    C3XXL = 2.8
    C4XXL = 2.9
    M3XXL = 2.5
    M4XXL = 2.4
    R3XXL = 2.5
    R4XXL = 2.3


class AWSRamPerCore:
    ORDER = [2.0, 4.0, 8.0]
    """
    aws RAM per core
    """
    C3L = 2.0
    C4L = 2.0
    M3L = 4.0
    M4L = 4.0
    R3L = 8.0
    R4L = 8.0
    C3XL = 2.0
    C4XL = 2.0
    M3XL = 4.0
    M4XL = 4.0
    R3XL = 8.0
    R4XL = 8.0
    C3XXL = 2.0
    C4XXL = 2.0
    M3XXL = 4.0
    M4XXL = 4.0
    R3XXL = 8.0
    R4XXL = 8.0


class AWSDiskType:
    ORDER = ["EBS", "SSD", "SSD+EBS"]
    """
    aws disk type (SSD, SSD + EBS-optimized, or EBS only?)
    """
    C3L = "SSD"
    C4L = "EBS"
    M3L = "SSD"
    M4L = "EBS"
    R3L = "SSD"
    R4L = "EBS"
    C3XL = "SSD+EBS"
    C4XL = "EBS"
    M3XL = "SSD+EBS"
    M4XL = "EBS"
    R3XL = "SSD+EBS"
    R4XL = "EBS"
    C3XXL = "SSD+EBS"
    C4XXL = "EBS"
    M3XXL = "SSD+EBS"
    M4XXL = "EBS"
    R3XXL = "SSD+EBS"
    R4XXL = "EBS"


class AWSDiskSpeed:
    ORDER = [300.0, 425.0, 450.0, 500.0, 750.0, 850.0, 1000.0, 1700.0]
    """
    aws disk speed (in terms of Max Bandwidth (Mbps) on (EBS))
    """
    C3L = 300.0  # hacked, unknown
    C4L = 500.0
    M3L = 300.0  # hacked, unknown
    M4L = 450.0
    R3L = 300.0  # hacked, unknown
    R4L = 425.0
    C3XL = 500.0
    C4XL = 750.0
    M3XL = 500.0
    M4XL = 750.0
    R3XL = 500.0
    R4XL = 850.0
    C3XXL = 1000.0
    C4XXL = 1000.0
    M3XXL = 1000.0
    M4XXL = 1000.0
    R3XXL = 1000.0
    R4XXL = 1700.0


class AWSNetworkCapacity:
    ORDER = ["Moderate", "High", "UpToTen"]
    """
    aws network capacity
    """
    C3L = "Moderate"
    C4L = "Moderate"
    M3L = "Moderate"
    M4L = "Moderate"
    R3L = "Moderate"
    R4L = "UpToTen"
    C3XL = "High"
    C4XL = "High"
    M3XL = "High"
    M4XL = "High"
    R3XL = "Moderate"
    R4XL = "UpToTen"
    C3XXL = "High"
    C4XXL = "High"
    M3XXL = "High"
    M4XXL = "High"
    R3XXL = "High"
    R4XXL = "UpToTen"

