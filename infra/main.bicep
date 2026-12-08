@description('Location for Storage Data Lake, Static Website, and Function App')
param dataLocation string = 'indonesiacentral'

@description('Location for Analytics & ML compute services (Synapse, Azure ML, ADF)')
param analyticsLocation string = 'eastasia'

@description('Email address for operational alerts and Azure consumption budget warnings')
param alertEmail string = 'maulananaufal092@gmail.com'

@description('Existing ADLS Gen2 Data Lake Storage Account name')
param dataLakeStorageName string = 'nyctaxil0224'

@description('Existing Static Website Storage Account name')
param webUiStorageName string = 'projectnyctaxi9140'

@description('Existing Azure Function App name')
param functionAppName string = 'func-nyctaxi-predict'

@description('Existing Synapse Analytics Workspace name')
param synapseWorkspaceName string = 'syn-nyctaxi-ea'

@description('Existing Azure ML Workspace name')
param mlWorkspaceName string = 'ml-nyctaxi-ea'

@description('Existing Azure Data Factory name')
param dataFactoryName string = 'adf-nyctaxi-ea'

@description('Monthly subscription/RG alert budget limit in USD')
param monthlyBudgetUsd int = 50

// Role Definition GUIDs (Azure built-in roles)
var roleStorageBlobDataContributor = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'ba92f5b4-2d11-453d-a403-e96b0029c9fe')
var roleStorageBlobDataReader = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '2a2b9908-6ea1-4ae2-8e65-a410df84e7d1')
var roleAmlDataScientist = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'f6c7c914-8db3-469d-8ca1-694a8f32e121')

resource dataLake 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: dataLakeStorageName
  location: dataLocation
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    isHnsEnabled: true
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource dataLakeContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  name: '${dataLake.name}/default/nyc-taxi-data'
  properties: {
    publicAccess: 'None'
  }
}

resource webUiStorage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: webUiStorageName
  location: dataLocation
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource appInsightsFunc 'Microsoft.Insights/components@2020-02-02' = {
  name: functionAppName
  location: dataLocation
  kind: 'web'
  properties: {
    Application_Type: 'web'
  }
}

resource funcPlan 'Microsoft.Web/serverfarms@2023-12-01' = {
  name: 'ASP-ProjectNYCTaxi-b74d'
  location: dataLocation
  sku: {
    name: 'FC1'
    tier: 'FlexConsumption'
  }
  kind: 'functionapp'
  properties: {
    reserved: true
  }
}

resource functionApp 'Microsoft.Web/sites@2023-12-01' = {
  name: functionAppName
  location: dataLocation
  kind: 'functionapp,linux'
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    serverFarmId: funcPlan.id
    httpsOnly: true
    siteConfig: {
      cors: {
        allowedOrigins: [
          'https://${webUiStorageName}.z45.web.${environment().suffixes.storage}'
        ]
      }
    }
  }
}

resource synapseWorkspace 'Microsoft.Synapse/workspaces@2021-06-01' = {
  name: synapseWorkspaceName
  location: analyticsLocation
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    defaultDataLakeStorage: {
      accountUrl: 'https://${dataLake.name}.dfs.${environment().suffixes.storage}'
      filesystem: 'nyc-taxi-data'
    }
  }
}

resource sparkPool 'Microsoft.Synapse/workspaces/bigDataPools@2021-06-01' = {
  parent: synapseWorkspace
  name: 'sparknyctaxi'
  location: analyticsLocation
  properties: {
    nodeSizeFamily: 'MemoryOptimized'
    nodeSize: 'Small'
    autoScale: {
      enabled: true
      minNodeCount: 3
      maxNodeCount: 10
    }
    autoPause: {
      enabled: true
      delayInMinutes: 15
    }
    sparkVersion: '3.5'
  }
}

resource amlLogAnalytics 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'mlnyctaxiea4005330006'
  location: analyticsLocation
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource amlKeyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: 'mlnyctaxiea7743707391'
  location: analyticsLocation
  properties: {
    sku: {
      family: 'A'
      name: 'standard'
    }
    tenantId: subscription().tenantId
    enableRbacAuthorization: true
  }
}

resource amlStorage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'mlnyctaxiea8783146751'
  location: analyticsLocation
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource amlInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'mlnyctaxiea6720192471'
  location: analyticsLocation
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: amlLogAnalytics.id
  }
}

resource amlWorkspace 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: mlWorkspaceName
  location: analyticsLocation
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    friendlyName: mlWorkspaceName
    storageAccount: amlStorage.id
    keyVault: amlKeyVault.id
    applicationInsights: amlInsights.id
  }
}

resource dataFactory 'Microsoft.DataFactory/factories@2018-06-01' = {
  name: dataFactoryName
  location: analyticsLocation
  identity: {
    type: 'SystemAssigned'
  }
}

// Required RBAC Assignments for Pipeline Managed Identities
resource funcReaderRbac 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(dataLake.id, functionApp.id, 'BlobReader')
  scope: dataLake
  properties: {
    principalId: functionApp.identity.principalId
    roleDefinitionId: roleStorageBlobDataReader
    principalType: 'ServicePrincipal'
  }
}

resource adfDataLakeRbac 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(dataLake.id, dataFactory.id, 'BlobContrib')
  scope: dataLake
  properties: {
    principalId: dataFactory.identity.principalId
    roleDefinitionId: roleStorageBlobDataContributor
    principalType: 'ServicePrincipal'
  }
}

resource amlDataLakeRbac 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(dataLake.id, amlWorkspace.id, 'BlobContrib')
  scope: dataLake
  properties: {
    principalId: amlWorkspace.identity.principalId
    roleDefinitionId: roleStorageBlobDataContributor
    principalType: 'ServicePrincipal'
  }
}

resource adfAmlRbac 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(amlWorkspace.id, dataFactory.id, 'AmlScientist')
  scope: amlWorkspace
  properties: {
    principalId: dataFactory.identity.principalId
    roleDefinitionId: roleAmlDataScientist
    principalType: 'ServicePrincipal'
  }
}

// Operational Monitoring & Cost Guardrails
resource opsActionGroup 'Microsoft.Insights/actionGroups@2023-01-01' = {
  name: 'ag-nyctaxi-ops'
  location: 'Global'
  properties: {
    groupShortName: 'nyctaxiops'
    enabled: true
    emailReceivers: [
      {
        name: 'PrimaryOpsEmail'
        emailAddress: alertEmail
        useCommonAlertSchema: true
      }
    ]
  }
}

resource adfFailureAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = {
  name: 'alert-adf-pipeline-failed-runs'
  location: 'Global'
  properties: {
    description: 'Notify when PL_NYCTAXI_DAILY_FORECAST records any failed ADF pipeline run.'
    severity: 1
    enabled: true
    scopes: [
      dataFactory.id
    ]
    evaluationFrequency: 'PT5M'
    windowSize: 'PT15M'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [
        {
          name: 'FailedPipelineRuns'
          metricName: 'PipelineFailedRuns'
          operator: 'GreaterThanOrEqual'
          threshold: 1
          timeAggregation: 'Total'
          criterionType: 'StaticThresholdCriterion'
        }
      ]
    }
    actions: [
      {
        actionGroupId: opsActionGroup.id
      }
    ]
  }
}

resource funcServerExceptionAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = {
  name: 'alert-func-server-exceptions'
  location: 'Global'
  properties: {
    description: 'Notify when Azure Function Application Insights records server exceptions.'
    severity: 2
    enabled: true
    scopes: [
      appInsightsFunc.id
    ]
    evaluationFrequency: 'PT5M'
    windowSize: 'PT15M'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [
        {
          name: 'ServerExceptions'
          metricName: 'exceptions/server'
          operator: 'GreaterThanOrEqual'
          threshold: 3
          timeAggregation: 'Count'
          criterionType: 'StaticThresholdCriterion'
        }
      ]
    }
    actions: [
      {
        actionGroupId: opsActionGroup.id
      }
    ]
  }
}

resource rgMonthlyBudget 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'budget-project-nyctaxi-monthly'
  properties: {
    category: 'Cost'
    amount: monthlyBudgetUsd
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: '2026-12-01T00:00:00Z'
    }
    notifications: {
      Actual_50: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 50
        contactEmails: [
          alertEmail
        ]
      }
      Actual_85: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 85
        contactEmails: [
          alertEmail
        ]
      }
      Forecasted_100: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 100
        thresholdType: 'Forecasted'
        contactEmails: [
          alertEmail
        ]
      }
    }
  }
}
