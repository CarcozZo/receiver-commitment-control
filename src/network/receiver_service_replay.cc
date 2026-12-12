#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

struct MessageMeta
{
    uint32_t seq = 0;
    double arrivalMs = 0.0;
    std::string route;
    uint32_t sizeBytes = 0;
    double deadlineMs = 0.0;
    std::string action;
    double fce = 0.0;
    double progress = 0.0;
    double debt = 0.0;
    double debtIncrement = 0.0;
    double resourceWaste = 0.0;
    uint32_t suppressed = 0;
    std::string claimId;
    std::string role;
    Time sentAt = Seconds(0);
    bool sent = false;
    bool received = false;
    bool onTime = false;
    double latencyMs = std::numeric_limits<double>::quiet_NaN();
};

struct QueueTracker
{
    Time last = Seconds(0);
    uint32_t current = 0;
    uint32_t maximum = 0;
    double area = 0.0;

    void Update(uint32_t oldValue, uint32_t newValue)
    {
        const Time now = Simulator::Now();
        area += current * (now - last).GetSeconds();
        current = newValue;
        maximum = std::max(maximum, newValue);
        last = now;
    }

    double Mean(double stopSeconds)
    {
        area += current * (Seconds(stopSeconds) - last).GetSeconds();
        last = Seconds(stopSeconds);
        return area / std::max(1e-12, stopSeconds);
    }
};

static std::map<uint32_t, MessageMeta> g_messages;
static std::vector<double> g_latenciesMs;
static uint64_t g_serviceBytes = 0;
static uint64_t g_verifierBytes = 0;
static uint32_t g_late = 0;

static std::vector<std::string>
Split(const std::string& line)
{
    std::vector<std::string> values;
    std::stringstream stream(line);
    std::string value;
    while (std::getline(stream, value, ','))
    {
        if (!value.empty() && value.back() == '\r')
        {
            value.pop_back();
        }
        values.push_back(value);
    }
    return values;
}

static void
ReceivePacket(Ptr<Socket> socket, bool verifier)
{
    Address from;
    while (Ptr<Packet> packet = socket->RecvFrom(from))
    {
        SeqTsHeader header;
        packet->RemoveHeader(header);
        const uint32_t seq = header.GetSeq();
        auto iterator = g_messages.find(seq);
        if (iterator == g_messages.end())
        {
            continue;
        }
        MessageMeta& meta = iterator->second;
        meta.received = true;
        const double latency = (Simulator::Now() - meta.sentAt).GetMilliSeconds();
        meta.latencyMs = latency;
        meta.onTime = latency <= meta.deadlineMs;
        g_latenciesMs.push_back(latency);
        if (!meta.onTime)
        {
            ++g_late;
        }
        if (verifier)
        {
            g_verifierBytes += meta.sizeBytes;
        }
        else
        {
            g_serviceBytes += meta.sizeBytes;
        }
    }
}

static void
ReceiveService(Ptr<Socket> socket)
{
    ReceivePacket(socket, false);
}

static void
ReceiveVerifier(Ptr<Socket> socket)
{
    ReceivePacket(socket, true);
}

static void
SendPacket(Ptr<Socket> socket, Address destination, uint32_t seq)
{
    auto iterator = g_messages.find(seq);
    if (iterator == g_messages.end())
    {
        return;
    }
    MessageMeta& meta = iterator->second;
    SeqTsHeader header;
    header.SetSeq(seq);
    const uint32_t headerSize = header.GetSerializedSize();
    Ptr<Packet> packet = Create<Packet>(meta.sizeBytes > headerSize ? meta.sizeBytes - headerSize : 1);
    packet->AddHeader(header);
    meta.sentAt = Simulator::Now();
    meta.sent = true;
    socket->SendTo(packet, 0, destination);
}

static double
Quantile(std::vector<double> values, double probability)
{
    if (values.empty())
    {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double position = probability * (values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    const double fraction = position - lower;
    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

int
main(int argc, char* argv[])
{
    std::string schedulePath;
    std::string regime = "adequate";
    std::string method = "unknown";
    std::string outputPath;
    std::string packetOutputPath;
    uint32_t seed = 20260801;
    CommandLine command;
    command.AddValue("schedule", "CSV schedule path", schedulePath);
    command.AddValue("regime", "adequate|delayed_scarce|bursty_bottleneck", regime);
    command.AddValue("method", "policy method label", method);
    command.AddValue("seed", "independent run seed", seed);
    command.AddValue("output", "output CSV path", outputPath);
    command.AddValue("packet-output", "per-packet output CSV path", packetOutputPath);
    command.Parse(argc, argv);

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(seed - 20260800);

    std::ifstream schedule(schedulePath);
    std::string line;
    std::getline(schedule, line);
    const auto header = Split(line);
    std::map<std::string, size_t> columns;
    for (size_t index = 0; index < header.size(); ++index)
    {
        columns[header[index]] = index;
    }
    const std::vector<std::string> required = {
        "seq", "arrival_ms", "route", "size_bytes", "deadline_ms", "action",
        "fce", "progress", "debt", "debt_increment", "resource_waste",
        "suppressed", "claim_id", "role"};
    for (const auto& name : required)
    {
        if (columns.find(name) == columns.end())
        {
            NS_FATAL_ERROR("schedule missing column " << name);
        }
    }
    double lastArrivalMs = 0.0;
    while (std::getline(schedule, line))
    {
        const auto values = Split(line);
        if (values.size() < header.size())
        {
            continue;
        }
        MessageMeta meta;
        meta.seq = static_cast<uint32_t>(std::stoul(values[columns["seq"]]));
        meta.arrivalMs = std::stod(values[columns["arrival_ms"]]);
        meta.route = values[columns["route"]];
        meta.sizeBytes = static_cast<uint32_t>(std::stoul(values[columns["size_bytes"]]));
        meta.deadlineMs = std::stod(values[columns["deadline_ms"]]);
        meta.action = values[columns["action"]];
        meta.fce = std::stod(values[columns["fce"]]);
        meta.progress = std::stod(values[columns["progress"]]);
        meta.debt = std::stod(values[columns["debt"]]);
        meta.debtIncrement = std::stod(values[columns["debt_increment"]]);
        meta.resourceWaste = std::stod(values[columns["resource_waste"]]);
        meta.suppressed = static_cast<uint32_t>(std::stoul(values[columns["suppressed"]]));
        meta.claimId = values[columns["claim_id"]];
        meta.role = values[columns["role"]];
        g_messages[meta.seq] = meta;
        lastArrivalMs = std::max(lastArrivalMs, meta.arrivalMs);
    }

    std::string sharedRate = "20Mbps";
    std::string verifierRate = "10Mbps";
    std::string sharedDelay = "20ms";
    std::string verifierDelay = "20ms";
    std::string backgroundRate = "4Mbps";
    double sharedLoss = 0.001;
    double verifierLoss = 0.001;
    double verifierRateMbps = 10.0;
    if (regime == "delayed_scarce")
    {
        sharedRate = "8Mbps";
        verifierRate = "2Mbps";
        sharedDelay = "80ms";
        verifierDelay = "90ms";
        backgroundRate = "4Mbps";
        sharedLoss = 0.01;
        verifierLoss = 0.01;
        verifierRateMbps = 2.0;
    }
    else if (regime == "bursty_bottleneck")
    {
        sharedRate = "5Mbps";
        verifierRate = "3Mbps";
        sharedDelay = "120ms";
        verifierDelay = "90ms";
        backgroundRate = "4.5Mbps";
        sharedLoss = 0.02;
        verifierLoss = 0.02;
        verifierRateMbps = 3.0;
    }

    NodeContainer nodes;
    nodes.Create(5);
    Ptr<Node> source = nodes.Get(0);
    Ptr<Node> router = nodes.Get(1);
    Ptr<Node> receiver = nodes.Get(2);
    Ptr<Node> verifier = nodes.Get(3);
    Ptr<Node> background = nodes.Get(4);
    InternetStackHelper internet;
    internet.Install(nodes);

    PointToPointHelper access;
    access.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
    access.SetChannelAttribute("Delay", StringValue("1ms"));
    NetDeviceContainer sourceAccess = access.Install(source, router);
    NetDeviceContainer backgroundAccess = access.Install(background, router);

    PointToPointHelper shared;
    shared.SetDeviceAttribute("DataRate", StringValue(sharedRate));
    shared.SetChannelAttribute("Delay", StringValue(sharedDelay));
    shared.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("100p"));
    NetDeviceContainer sharedDevices = shared.Install(router, receiver);

    PointToPointHelper verifierLink;
    verifierLink.SetDeviceAttribute("DataRate", StringValue(verifierRate));
    verifierLink.SetChannelAttribute("Delay", StringValue(verifierDelay));
    verifierLink.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("40p"));
    NetDeviceContainer verifierDevices = verifierLink.Install(router, verifier);

    Ptr<RateErrorModel> sharedError = CreateObject<RateErrorModel>();
    sharedError->SetAttribute("ErrorRate", DoubleValue(sharedLoss));
    sharedError->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
    sharedDevices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(sharedError));
    Ptr<RateErrorModel> verifierError = CreateObject<RateErrorModel>();
    verifierError->SetAttribute("ErrorRate", DoubleValue(verifierLoss));
    verifierError->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
    verifierDevices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(verifierError));

    Ipv4AddressHelper address;
    address.SetBase("10.1.0.0", "255.255.255.0");
    Ipv4InterfaceContainer sourceInterfaces = address.Assign(sourceAccess);
    address.SetBase("10.1.1.0", "255.255.255.0");
    Ipv4InterfaceContainer backgroundInterfaces = address.Assign(backgroundAccess);
    address.SetBase("10.1.2.0", "255.255.255.0");
    Ipv4InterfaceContainer sharedInterfaces = address.Assign(sharedDevices);
    address.SetBase("10.1.3.0", "255.255.255.0");
    Ipv4InterfaceContainer verifierInterfaces = address.Assign(verifierDevices);
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    const uint16_t servicePort = 9000;
    const uint16_t verifierPort = 9001;
    const uint16_t backgroundPort = 9100;
    Ptr<Socket> serviceSink = Socket::CreateSocket(receiver, UdpSocketFactory::GetTypeId());
    serviceSink->Bind(InetSocketAddress(Ipv4Address::GetAny(), servicePort));
    serviceSink->SetRecvCallback(MakeCallback(&ReceiveService));
    Ptr<Socket> verifierSink = Socket::CreateSocket(verifier, UdpSocketFactory::GetTypeId());
    verifierSink->Bind(InetSocketAddress(Ipv4Address::GetAny(), verifierPort));
    verifierSink->SetRecvCallback(MakeCallback(&ReceiveVerifier));

    PacketSinkHelper backgroundSink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), backgroundPort));
    ApplicationContainer sinkApplication = backgroundSink.Install(receiver);
    sinkApplication.Start(Seconds(0.0));
    const double stopSeconds = lastArrivalMs / 1000.0 + 2.0;
    sinkApplication.Stop(Seconds(stopSeconds));
    OnOffHelper backgroundSource("ns3::UdpSocketFactory", InetSocketAddress(sharedInterfaces.GetAddress(1), backgroundPort));
    backgroundSource.SetAttribute("DataRate", StringValue(backgroundRate));
    backgroundSource.SetAttribute("PacketSize", UintegerValue(1200));
    backgroundSource.SetAttribute("OnTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.18]"));
    backgroundSource.SetAttribute("OffTime", StringValue(regime == "bursty_bottleneck" ? "ns3::ExponentialRandomVariable[Mean=0.04]" : "ns3::ExponentialRandomVariable[Mean=0.15]"));
    ApplicationContainer backgroundApplication = backgroundSource.Install(background);
    backgroundApplication.Start(Seconds(0.05));
    backgroundApplication.Stop(Seconds(stopSeconds - 0.1));

    QueueTracker sharedQueue;
    QueueTracker verifierQueue;
    DynamicCast<PointToPointNetDevice>(sharedDevices.Get(0))->GetQueue()->TraceConnectWithoutContext("PacketsInQueue", MakeCallback(&QueueTracker::Update, &sharedQueue));
    DynamicCast<PointToPointNetDevice>(verifierDevices.Get(0))->GetQueue()->TraceConnectWithoutContext("PacketsInQueue", MakeCallback(&QueueTracker::Update, &verifierQueue));

    Ptr<Socket> serviceSocket = Socket::CreateSocket(source, UdpSocketFactory::GetTypeId());
    Ptr<Socket> verifierSocket = Socket::CreateSocket(source, UdpSocketFactory::GetTypeId());
    Address serviceDestination = InetSocketAddress(sharedInterfaces.GetAddress(1), servicePort);
    Address verifierDestination = InetSocketAddress(verifierInterfaces.GetAddress(1), verifierPort);
    for (const auto& pair : g_messages)
    {
        const MessageMeta& meta = pair.second;
        if (meta.route == "service")
        {
            Simulator::Schedule(MilliSeconds(meta.arrivalMs), &SendPacket, serviceSocket, serviceDestination, meta.seq);
        }
        else if (meta.route == "verifier")
        {
            Simulator::Schedule(MilliSeconds(meta.arrivalMs), &SendPacket, verifierSocket, verifierDestination, meta.seq);
        }
    }

    Simulator::Stop(Seconds(stopSeconds));
    Simulator::Run();

    uint32_t sent = 0;
    uint32_t received = 0;
    uint32_t suppressed = 0;
    double scheduledFce = 0.0;
    double receivedFce = 0.0;
    double scheduledProgress = 0.0;
    double deliveredProgress = 0.0;
    double onTimeProgress = 0.0;
    double scheduledDebtIncrement = 0.0;
    double receivedDebtIncrement = 0.0;
    double scheduledWaste = 0.0;
    double lateOrLostWaste = 0.0;
    double terminalDebt = 0.0;
    for (const auto& pair : g_messages)
    {
        const MessageMeta& meta = pair.second;
        sent += meta.sent ? 1 : 0;
        received += meta.received ? 1 : 0;
        suppressed += meta.suppressed;
        scheduledFce += meta.fce;
        scheduledProgress += meta.progress;
        scheduledDebtIncrement += meta.debtIncrement;
        scheduledWaste += meta.resourceWaste;
        if (meta.received)
        {
            receivedFce += meta.fce;
            deliveredProgress += meta.progress;
            receivedDebtIncrement += meta.debtIncrement;
            if (meta.onTime)
            {
                onTimeProgress += meta.progress;
            }
        }
        if (meta.sent && (!meta.received || !meta.onTime))
        {
            lateOrLostWaste += meta.resourceWaste;
        }
        terminalDebt = meta.debt;
    }
    const uint32_t lost = sent - received;
    const double throughputMbps = 8.0 * (g_serviceBytes + g_verifierBytes) / (stopSeconds * 1060000.0);
    const double verifierUtilization = 8.0 * g_verifierBytes / (stopSeconds * verifierRateMbps * 1060000.0);
    const double sharedMeanQueue = sharedQueue.Mean(stopSeconds);
    const double verifierMeanQueue = verifierQueue.Mean(stopSeconds);

    std::ofstream output(outputPath);
    output << "method,regime,seed,schedule_rows,network_sent,network_received,packet_loss_ratio,p50_latency_ms,p95_latency_ms,p99_latency_ms,throughput_mbps,deadline_miss_ratio,shared_queue_mean,shared_queue_max,verifier_queue_mean,verifier_queue_max,verifier_utilization,traffic_bytes,scheduled_fce,received_fce,scheduled_progress,delivered_progress,on_time_progress,scheduled_debt_increment,received_debt_increment,scheduled_waste,late_or_lost_waste,terminal_scheduled_debt,hard_suppression\n";
    output << method << ',' << regime << ',' << seed << ',' << g_messages.size() << ',' << sent << ',' << received << ','
           << std::setprecision(12) << static_cast<double>(lost) / std::max(1u, sent) << ','
           << Quantile(g_latenciesMs, 0.50) << ',' << Quantile(g_latenciesMs, 0.95) << ',' << Quantile(g_latenciesMs, 0.99) << ','
           << throughputMbps << ',' << static_cast<double>(g_late + lost) / std::max(1u, sent) << ','
           << sharedMeanQueue << ',' << sharedQueue.maximum << ',' << verifierMeanQueue << ',' << verifierQueue.maximum << ','
           << verifierUtilization << ',' << (g_serviceBytes + g_verifierBytes) << ','
           << scheduledFce << ',' << receivedFce << ','
           << scheduledProgress << ',' << deliveredProgress << ',' << onTimeProgress << ','
           << scheduledDebtIncrement << ',' << receivedDebtIncrement << ','
           << scheduledWaste << ',' << lateOrLostWaste << ',' << terminalDebt << ','
           << static_cast<double>(suppressed) / std::max<size_t>(1, g_messages.size()) << '\n';

    std::ofstream packetOutput(packetOutputPath);
    packetOutput << "method,regime,seed,seq,claim_id,role,route,action,sent,received,lost,latency_ms,deadline_ms,on_time,scheduled_fce,realized_fce,scheduled_progress,delivered_progress,on_time_progress,scheduled_debt_increment,received_debt_increment,scheduled_waste,late_or_lost_waste\n";
    for (const auto& pair : g_messages)
    {
        const MessageMeta& meta = pair.second;
        const bool lostPacket = meta.sent && !meta.received;
        packetOutput << method << ',' << regime << ',' << seed << ',' << meta.seq << ','
                     << meta.claimId << ',' << meta.role << ',' << meta.route << ',' << meta.action << ','
                     << int(meta.sent) << ',' << int(meta.received) << ',' << int(lostPacket) << ',';
        if (meta.received)
        {
            packetOutput << meta.latencyMs;
        }
        packetOutput << ',' << meta.deadlineMs << ',' << int(meta.onTime) << ','
                     << meta.fce << ',' << (meta.received ? meta.fce : 0.0) << ','
                     << meta.progress << ',' << (meta.received ? meta.progress : 0.0) << ','
                     << (meta.received && meta.onTime ? meta.progress : 0.0) << ','
                     << meta.debtIncrement << ',' << (meta.received ? meta.debtIncrement : 0.0) << ','
                     << meta.resourceWaste << ','
                     << (meta.sent && (!meta.received || !meta.onTime) ? meta.resourceWaste : 0.0) << '\n';
    }

    Simulator::Destroy();
    return 0;
}
